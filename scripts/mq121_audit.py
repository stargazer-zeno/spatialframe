"""Check MQ121 routes, predictions, outcomes, costs and joint failures independently.

python -B scripts/mq121_audit.py MQ16 MQ33 MQ39 MQ91 MQ101 MQ105 MQ116 RUN RESULT_PIN NEW_JSON
Uses the 609 allowed training IDs and independent scalar decisions. Output is aggregate.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import DATA, candidate, digest, dump, read
from mq30_data import plan, decode
from mq61_score import array
from mq66_verify import quality
from mq77_inputs import load, seal
from mq77_policy import require
from mq105_prepare import SOURCES
from mq111_audit import score
from mq114_audit import counts
from mq121_inputs import PROBE, LEGS
from mq121_score import frozen

same = np.testing.assert_array_equal
KEYS = ("q4", "q8", "iv")
NAMES = ("D", "L", "S", "Q", "P", "V", "A", "G", "K", "AV", "GV", "KV", "VL", "VN")


def visible(record, w, h, part):
    pts = record["joints"][0]
    same(record["boxes"][0], [0, 0, w, h])
    if part == "hand":
        ok = [candidate(pts, j, w, h) is not None for j in range(2)]
    else:
        ok = quality(pts, [w, h], part == "leg") >= .5
    return int(ok[1])-int(ok[0])


def labels(source, d):
    public, idx, _, _ = plan(source)
    path = DATA/"train_gold.jsonl"
    require(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "training manifest")
    use = {idx[i]["id"] for i in d["ids"]}
    require(len(use) == 609, "answer scope")
    with path.open("rb") as stream:
        table = decode(stream, use)
    by_sha = {r["sha"]: table[ref["id"]] for r, ref in zip(public, idx, strict=True) if ref["id"] in use}
    require(len(by_sha) == 609, "photo keys")
    return np.array([by_sha[sha] for sha in d["sha"]])


def action(arm, paired, side, pair):
    if arm == "D":
        return "direct"
    if paired:
        return "original"
    if arm in ("P", "Q") and pair:
        return "recovered"
    if side and (arm in ("P", "S") or "V" in arm):
        return "single"
    return "recovered" if "V" in arm and pair else "direct"


def verify_row(i, d, r, s, b, p, raw, matched, bill):
    old = bool(r["xy"])
    new = bool(r["alt_xy"]) and not old
    same([old, new, s], [bool(d["h"][i]), d["recover"][i], d["side"][i]])
    for arm in NAMES:
        step = action(arm, old, s, new)
        tile, fee = int(d["tiles"][i]), 0
        for j, k in enumerate(KEYS):
            if arm in ("VL", "VN") and j != 2:
                continue
            key = ("intern" if k == "iv" else k)+"_"
            if step == "direct":
                v = b[key+"D"][i]
                fee = sum(p["costs"]["D"])
            elif step == "single":
                v = s
            elif step == "recovered":
                if j == 2:
                    rec = matched[r["i"]][arm[-1]] if arm in ("VL", "VN") else raw[r["i"]]
                    margin = score(rec["logits"], r["alt_h"])
                    v = int(np.sign(margin)) if abs(margin) > 1e-12 else 0
                    fee = sum(rec["tokens"])
                else:
                    v = r["qwen"][k]
            else:
                code = "E" if j == 2 and arm[0] in "AGK" else "L"
                v = b[key+code][i]
                fee = sum(p["costs"][code+"Q"])
                if arm[0] in "GK" and d["rule"][i]:
                    v = d["rule"][i]
                if arm[0] == "K" and d["depth"][i]:
                    v = d["depth"][i]
            actual = d[arm+"_vote"][i]
            require(v == (actual if arm in ("VL", "VN") else actual[j]), "independent vote "+arm)
        require(fee == d[arm+"_cost"][i], "IV cost")
        for part in ("all", r["part"]):
            bill[arm][part].update({step: 1, "inputs": 2*int(step != "single"), "iv_tokens": fee,
                                    "iv_tiles": 2*tile*int(step != "single"),
                                    "iv_encoded": tile*(0 if step == "single" else 1 if step == "direct" else 2)})


def check_panel(d, mask, y, table):
    require(int(sum(mask)) == table["n"] and len(set(d["group"][mask])) == table["groups"], "group")
    yy = y[mask]
    correct = {}
    for arm, values in {**table["scores"], **table.get("iv_extra", {})}.items():
        pred = d[arm+"_vote"][mask].reshape(len(yy), -1)
        hits = pred == yy[:, None]
        correct[arm] = hits
        same(hits.sum(0), values["correct"])
        same((pred == 0).sum(0), values["unanswered"])
        same([(~hits.any(1)).sum(), hits.all(1).sum(), ((pred == -yy[:, None]).all(1)).sum()],
             [values["failed"], values["all_correct"], values["explicit_wrong"]])
    n = 0
    for pair, models in table["paired"].items():
        a, b = pair.split("-")
        for j, model in enumerate(KEYS):
            est = models[model]
            diff = correct[a][:, j].astype(int)-correct[b][:, j]
            same([int((diff == 1).sum()), int((diff == -1).sum()), int(diff.sum())],
                 [est["gain"], est["harm"], est["net"]])
            same([sum((d[b+"_vote"][mask, j] == 0) & correct[a][:, j]),
                  sum((d[a+"_vote"][mask, j] == 0) & correct[b][:, j])],
                 [est["tie_rescued"], est["tie_harm"]])
            n += 1
    for key, est in table.get("iv_pairs", {}).items():
        a, b = key.split("-")
        diff = correct[a][:, -1].astype(int)-correct[b][:, -1]
        same([(diff == 1).sum(), (diff == -1).sum(), diff.sum()], [est["gain"], est["harm"], est["net"]])
        n += 1
    for key, est in table.get("rescued_joint", {}).items():
        a, b = key.split("-")
        diff = correct[a].any(1).astype(int)-correct[b].any(1)
        same([(diff == 1).sum(), (diff == -1).sum()], [est["gain"], est["harm"]])
    return n


def main(source, lower, hands, base, index, probe, legs, run, pin, out):
    report = load(run/"results.json", pin)
    d = frozen(run, report["blind"])
    y = labels(source, d)
    for folder, code in ((lower/"data", SOURCES["lower"]), (hands/"data", SOURCES["hands"]),
                         (base/"decode", SOURCES["decode"]), (index/"blind", SOURCES["body"]),
                         (probe/"inputs", PROBE["inputs"]), (probe/"raw", PROBE["raw"])):
        seal(folder, code)
    raw_pin = seal(legs/"blind", LEGS)["raw"]
    seal(legs/"iv_raw", raw_pin)
    poses = {r["sha"]: r for folder in (lower, hands) for r in read(folder/"data/raw.jsonl")}
    body = array(index/"blind/body.npz")
    old = {r["i"]: r for r in load(base/"decode/decisions.json")}
    raw = {r["i"]: r for r in load(probe/"raw/logits.json")}
    matched = {r["i"]: r["scores"] for r in load(legs/"iv_raw/logits.json")}
    bill = {a: {p: Counter() for p in ("all", "hand", "foot", "leg")} for a in NAMES}
    for i, r in enumerate(load(probe/"inputs/rows.json")):
        s = visible(poses[r["photo"]["sha"]], *r["photo"]["size"], r["part"])
        verify_row(i, d, r, s, body, old[r["i"]], raw, matched, bill)
    for arm, table in load(run/"blind/budget.json")["arms"].items():
        for p, values in table.items():
            require(bill[arm][p] == Counter(values), "budget totals")
    h = d["h"] != 0
    q, s = d["recover"], d["side"] != 0
    masks = dict(all=np.ones(609, bool), lower=d["part"] != "hand", gap=~h, original=h, recovered=q,
                 single=s, single_only=s & ~q, pair_only=q & ~s, overlap=q & s, neither=~(s | h | q))
    masks.update({p: d["part"] == p for p in ("hand", "foot", "leg")})
    comparisons = sum(check_panel(d, use, y, report["panels"][k]) for k, use in masks.items())
    for name, values in report["single_control"].items():
        sides = d["side"]
        groups = [np.flatnonzero(masks[name] & s & masks[p]) for p in ("hand", "foot", "leg")]
        freq = counts(groups, y, sides == 1)
        left = sum((y == -1) & s & masks[name])
        require({str(int(k+left)): str(v) for k, v in freq.items()} == values["counts"], "allocation mass")
    before, after = (d[a+"_vote"] == y[:, None] for a in ("L", "V"))
    movement = {}
    for name, use in masks.items():
        grid = np.zeros((4, 4), int)
        np.add.at(grid, (before[use].sum(1), after[use].sum(1)), 1)
        movement[name] = grid.tolist()
    output = dict(results=pin, code=digest(Path(__file__)), policy_votes=609*(12*3+2),
                  paired=comparisons, exact_distributions=4, L_to_V_correct_models=movement,
                  evidence_verified=False)
    dump(out, output)
    print(comparisons, "contrasts", movement["all"], digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "source lower hands base index probe legs run pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
