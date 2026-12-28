"""Rebuild full-pair predictions, freeze fallback policies and charge input cost.

python -B scripts/mq121_decode.py SELECTED PIN MQ16 MQ49 MQ69 MQ80 MQ91 MQ93 MQ101 MQ105 MQ116 NEW
Inputs are sealed training observations. Only budget.json is public.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require, sign
from mq80_score import FROZEN
from mq91_decode import decisions
from mq93_fit import design
from mq101_audit import PINS, body_predictions, reorder
from mq105_prepare import SOURCES
from mq105_score import decode
from mq116_inputs import overlays
import mq121_inputs as inputs

ALL = MODELS+("iv",)
ARMS = ("D", "L", "S", "Q", "V", "P", "A", "G", "K", "AV", "GV", "KV")
EXTRA = ("VL", "VN")
same = np.testing.assert_array_equal


def restore(rows, probe, color, legs, d):
    """Recheck recovered Qwen palette votes and InternVL explicit-side votes."""
    seal(color/"blind", SOURCES["qwen"])
    seal(probe/"inputs", inputs.PROBE["inputs"])
    require(seal(probe/"raw", inputs.PROBE["raw"])["inputs"] == inputs.PROBE["inputs"], "capture")
    alt = decode(rows, load(probe/"raw/logits.json"))
    used = d["recover"]
    lower = d["part"] != "hand"
    same(alt["restore"][lower], legs["restore"])
    same(alt["recovery_cost"][lower], legs["cost_restore"])
    same(alt["recovery_cost"] > 0, used)
    answers = np.zeros((len(rows), 3), int)
    answers[used, 2] = alt["restore"][used]
    for j, k in enumerate(MODELS):
        for name, subset in (("recover", ~lower), ("question", lower)):
            z = array(color/"blind"/f"{name}_{k}.npz")
            same(z["index"], d["ids"][subset])
            for n, i in enumerate(np.flatnonzero(subset)):
                r = rows[i]
                if not used[i]:
                    continue
                pred = int(sign(z["u"][n].mean()))*int(z["h"][n])
                require(z["h"][n] == r["alt_h"] and pred == r["qwen"][k], "new Qwen pair")
                answers[i, j] = pred
        same(answers[lower, j][used[lower]], legs[k+"_Q"][used[lower]])
    return answers, alt["recovery_cost"]


def combine(routes, direct, old, side, new):
    """Rows are mutually exclusive. A zero vote never triggers further calls."""
    require(np.isin(routes, [0, 1, 2, 3]).all() and (side[routes == 2] != 0).all(), "action")
    value = direct.copy()
    for code, arr in ((1, old), (2, side[:, None]), (3, new)):
        use = routes == code
        value[use] = arr[use]
    return value


def route_key(arm):
    if arm in ("A", "G", "K"):
        return "L"
    return "V" if arm in ("AV", "GV", "KV", "VL", "VN") else arm


def ledger(routes, cost, tiles):
    single, restored = routes == 2, routes == 3
    require((cost[single] == 0).all() and (cost[~single] > 0).all(), "bad token accounting")
    return dict(inputs=2*int(sum(~single)), single=int(sum(single)), recovered=int(sum(restored)),
                direct=int(sum(routes == 0)), original=int(sum(routes == 1)), iv_tokens=int(cost.sum()),
                iv_tiles=int(2*tiles[~single].sum()),
                iv_encoded=int((tiles*(1+(routes != 0)))[~single].sum()))


def main(selected, pin, source, color, original, depth, base, prior, index, probe, legs, out):
    info = seal(selected, pin)
    require(info["protocol"] == digest(inputs.PLAN) and info["code"] == digest(Path(inputs.__file__)),
            "route version")
    d = array(selected/"routes.npz")
    seal(index/"blind", SOURCES["body"])
    seal(original/"data", PINS["body"])
    seal(base/"inputs", SOURCES["index"])
    require(seal(base/"decode", SOURCES["decode"])["capture"] == inputs.PROBE["capture"], "MQ91")
    seal(probe/"inputs", inputs.PROBE["inputs"])
    seal(legs/"blind", inputs.LEGS)
    z = array(legs/"blind/decisions.npz")
    rows = load(probe/"inputs/rows.json")
    a = body_predictions(**array(original/"data/meta.npz"), source=source, base=base, body=original)
    old = array(index/"blind/body.npz")
    for k in a:
        same(a[k], old[k])
    for k in ("ids", "part", "group", "h"):
        same(a[k], d[k])
    same([r["i"] for r in rows], d["ids"])
    low = d["part"] != "hand"
    direct, pair = [np.column_stack([a[k+"_"+v] for k in ("q4", "q8", "intern")]) for v in "DL"]
    explicit = pair.copy()
    explicit[:, 2] = a["intern_E"]
    same(explicit[:, 2], [r["E"] for r in rows])
    same(pair[d["h"] == 0], direct[d["h"] == 0])
    raw = Path((base/"train.path").read_text().strip())/"data"
    seal(raw, inputs.PROBE["capture"])
    orig, rec, saved = (reorder(items, d["ids"]) for items in
                        (load(base/"inputs/rows.json"), read(raw/"raw.jsonl"), load(base/"decode/decisions.json")))
    require(all(decisions(r, v) == p for r, v, p in zip(orig, rec, saved, strict=True)), "IV raw decode")
    tiles = np.array([r["tiles"] for r in rec])
    token = {k: np.array([sum(p["costs"].get(key, p["costs"]["D"])) for p in saved])
             for k, key in (("D", "D"), ("L", "LQ"), ("A", "EQ"))}
    recovery, fee = restore(rows, probe, color, z, d)
    b = design(prior/"input")
    for k in ("ids", "part", "group", "h"):
        same(b[k], d[k])
    seal(depth/"freeze", FROZEN)
    cues = array(depth/"freeze/cues.npz")
    rule = (b["rule"]*d["h"]).astype(int)
    second = np.zeros(len(rows), int)
    second[cues["ix"]] = cues["C"]*cues["mult"]
    same(rule[low], z["rule"])
    same(second[low], z["depth"])
    same([np.count_nonzero(rule), np.count_nonzero(second)], [148, 64])
    geo, full = overlays(explicit, rule[:, None], second[:, None], (d["h"] == 0)[:, None])
    d.update(rule=rule, depth=second, tiles=tiles, new=recovery)
    data = dict(D=direct, L=pair, A=explicit, G=geo, K=full)
    d["D"] = np.zeros(len(rows), int)
    for arm in ("S", "Q", "V", "P", "AV", "GV", "KV"):
        base_arm = arm[0] if len(arm) == 2 else "L"
        data[arm] = combine(d[route_key(arm)], direct, data[base_arm], d["side"], recovery)
    for j, k in enumerate(ALL):
        for arm in ("D", "L", "K", "V"):
            ref = (arm if j == 2 else k+"_"+arm) if arm != "V" else k+"_V"
            same(data["KV" if arm == "V" else arm][low, j], z[ref])
    changed = {}
    for j, k in enumerate(MODELS):
        changed[k] = int(((b[k+"_R"] != pair[:, j]) & (d["h"] != 0)).sum())
        same(b[k+"_R"][low], pair[low, j])
    require(changed == {"q4": 1, "q8": 0}, "adaptive provenance")
    extra_cost = {}
    use = d["V"] == 3
    require(not use[~low].any(), "hand row without neutral prompt")
    for arm in EXTRA:
        votes, cost = data["V"][:, 2].copy(), fee.copy()
        votes[use] = z["restore_"+arm[1]][use[low]]
        cost[use] = z["cost_restore_"+arm[1]][use[low]]
        data[arm] = votes
        extra_cost[arm] = cost
    budget = {}
    for arm in ARMS+EXTRA:
        r = d[route_key(arm)]
        regular = token["A" if arm in ("A", "G", "K", "AV", "GV", "KV") else "L"]
        cost = np.select([r == 0, r == 1, r == 3], [token["D"], regular, extra_cost.get(arm, fee)], 0)
        d[arm+"_cost"] = cost
        d[arm+"_vote"] = data[arm]
        budget[arm] = {part: ledger(r[ix], cost[ix], tiles[ix]) for part, ix in
                       [("all", np.ones(len(rows), bool))]+[(p, d["part"] == p) for p in inputs.SIZES]}
    out.mkdir()
    np.savez(out/"decisions.npz", **d)
    dump(out/"budget.json", dict(arms=budget, adaptive_pair_mismatches=changed,
                                 geometry=int(sum(rule != 0)), depth=int(sum(second != 0))))
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)), protocol=info["protocol"],
                               files={p.name: digest(p) for p in out.iterdir()}))
    print({a: (budget[a]["all"]["inputs"], budget[a]["all"]["iv_tokens"]) for a in budget})
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "selected pin source color original depth base prior index probe legs out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
