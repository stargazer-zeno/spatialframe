"""Score the sealed MQ105 one-step policies only on the 609 approved train IDs.

python -B scripts/mq105_score.py MQ16 MQ101 INPUTS RAW INPUT_SHA RAW_SHA NEW_JSON
All routing precedes capture. Oracle numbers are diagnostics, never predictions.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq91_backend import REVISION
from mq91_decode import margins
from mq101_audit import answers, paired, same
import mq105_capture as capture
from mq105_prepare import SOURCES, versions, requests

PARTS = ("hand", "foot", "leg")


def decode(rows, raw):
    bank = {r["i"]: r for r in raw}
    require(len(bank) == len(raw) and set(bank) == {r["i"] for r in rows if r["h"] or r["recovered"]},
            "invalid capture support")
    out = []
    for r in rows:
        y = r["E"]
        item = dict(E=y, restore=y, full=y, zoom=y, pair_cost=0, recovery_cost=0)
        if r["i"] in bank:
            a = bank[r["i"]]
            arms = ["full", "zoom"] if r["h"] else ["restore"]
            require(a["arms"] == arms and a["views"] == len(a["tokens"]) == len(a["logits"]) ==
                    2*len(arms) and min(a["tokens"]) > 256*a["tiles"], "treatment shape")
            if r["h"]:
                require(a["tokens"][:2] == a["tokens"][2:] and a["tiles"] == 1, "unmatched crop")
                item["pair_cost"] = sum(a["tokens"][:2])
            else:
                item["recovery_cost"] = sum(a["tokens"])
            for j, arm in enumerate(arms):
                s = margins(a["logits"][2*j:2*j+2], False)
                item[arm] = int(sign(s.mean())) * (r["h"] or r["alt_h"])
        out.append(item)
    return {key: np.array([r[key] for r in out]) for key in out[0]}


def policies(a, flags):
    """Select only the requested output, never the unpurchased alternative."""
    after = np.where(flags["recovered"], a["restore"], a["E"])
    identity = np.where(flags["identity"], -after, after)
    require(not (flags["identity"] & ~flags["pair"]).any()
            and not (flags["recovered"] & flags["pair"]).any(), "wrong support")
    result = dict(E=a["E"], restore=after, identity=identity)
    for name, flag, arm in (("agent", "agent", "zoom"), ("control", "agent", "full"),
                            ("random", "random", "zoom"), ("margin", "margin", "zoom"),
                            ("all", "eligible", "zoom")):
        use = flags[flag]
        require(not (use & (~flags["pair"] | flags["identity"])).any(), "unavailable request")
        result[name] = np.where(use & (a[arm] != 0), a[arm], identity)
    return result


def evaluate(rows, a, body, y):
    g, part = body["group"], body["part"]
    mask = {k: np.array([r[k] for r in rows], dtype=bool)
            for k in ("recovered", "matched", "identity", "agent", "random", "margin")}
    dual = mask["pair"] = body["h"] != 0
    mask["eligible"] = dual & ~mask["identity"]
    strategies = policies(a, mask)
    parts = {"all": np.ones(len(y), dtype=bool), **{k: part == k for k in PARTS}}
    require(np.isin(y, (-1, 1)).all(), "target support")
    for k in PARTS:
        require(len({int(sum(mask[p] & parts[k])) for p in ("agent", "margin", "random")}) == 1,
                "unequal requests")

    def change(old, new, sub):
        require(sub.any(), "empty subset")
        return dict(before=int(sum((old == y) & sub)), after=int(sum((new == y) & sub)),
                    **paired(old[sub], new[sub], y[sub], g[sub]))

    loc = {}
    for label, sub in parts.items():
        recover = sub & mask["recovered"]
        counts = Counter(r["reason"] for r, m in zip(rows, sub) if m and not r["h"])
        cell = dict(n=int(sum(sub)), paired=int(sum(sub & dual)), reasons=dict(counts),
                    recovered=int(sum(recover)), remaining=int(sum(sub & ~dual & ~recover)))
        for k in ("q4", "q8", "intern"):
            old = body[k+"_L"] if k != "intern" else a["E"]
            new = old.copy()
            new[recover] = ([r["qwen"][k] for r, ok in zip(rows, recover) if ok]
                            if k != "intern" else a["restore"][recover])
            cell[k] = dict(change(old, new, sub),
                           rescued_subset=[int(sum(v[recover] == y[recover])) for v in (old, new)])
        loc[label] = cell

    action = {}
    for label, sub in parts.items():
        x = sub & dual
        action[label] = dict(n=int(x.sum()), F_to_Z=change(a["full"], a["zoom"], x),
                             E_to_Z=change(a["E"], a["zoom"], x),
                             unknown={k: int(sum((a[k] == 0) & x)) for k in ("full", "zoom")})

    results = {}
    for name, pred in strategies.items():
        selected = dict(control="agent", all="eligible").get(name, name)
        use = mask[selected] if selected in ("agent", "margin", "random", "eligible") else np.zeros(len(y), bool)
        relocalize = name != "E"
        tokens = sum(sum(r["tokens"]) for r in rows) + int(sum(a["pair_cost"][use]))
        if relocalize:
            tokens += int(sum(a["recovery_cost"]))
        results[name] = dict(correct=int(sum(pred == y)), unknown=int(sum(pred == 0)),
                             requests=int(sum(use)), tokens=tokens,
                             inputs=int(2*(len(y)+use.sum()+relocalize*mask["recovered"].sum())),
                             parts={k: int(sum((pred == y) & parts[k])) for k in PARTS})
    contrasts = {}
    for old, new in (("restore", "identity"), ("identity", "agent"), ("E", "agent"),
                     ("restore", "agent"), ("random", "agent"), ("margin", "agent"),
                     ("control", "agent"), ("all", "agent")):
        contrasts[old+"_to_"+new] = change(strategies[old], strategies[new], parts["all"])

    best = np.logical_or.reduce([a[k] == y for k in ("E", "restore", "zoom", "full")])
    best |= (strategies["identity"] == y)
    bounds = dict(unconstrained=int(sum(best)), residual=int(sum(~best)),
                  residual_pair=int(sum(~best & dual)), fallback_errors=int(sum(~dual & (a["E"] != y))),
                  restored_errors=int(sum(~dual & (strategies["restore"] != y))))
    # Among candidate action requests: optimal K per part, otherwise keep the base response.
    base = strategies["identity"]
    for keys, title in ((("zoom",), "zoom_budget"), (("zoom", "full"), "both_budget")):
        gains = mask["eligible"] & (base != y) & np.logical_or.reduce([a[k] == y for k in keys])
        budget_gain = sum(min(int(sum(gains & parts[k])), int(sum(mask["agent"] & parts[k]))) for k in PARTS)
        bounds[title] = dict(gain=budget_gain, correct=int(sum(base == y))+budget_gain,
                             available=int(sum(gains)), selected=int(sum(gains & mask["agent"])))
    return dict(localization=loc, action=action, policies=results, comparisons=contrasts,
                upper=bounds, support={k: int(sum(m)) for k, m in mask.items()})


def run(source, previous, folder, raw, input_sha, raw_sha, output):
    meta = seal(folder, input_sha)
    require(meta["version"] == versions(), "input version")
    run_info = seal(raw, raw_sha)
    require(run_info["inputs"] == input_sha and run_info["model"] == REVISION and
            run_info["code"] == digest(Path(capture.__file__)), "capture provenance")
    seal(previous/"blind", SOURCES["body"])
    body = array(previous/"blind/body.npz")
    rows = load(folder/"rows.json")
    res = load(raw/"logits.json")
    same([r["i"] for r in rows], body["ids"], "cohort ID")
    same([r["h"] for r in rows], body["h"], "assignments")
    same([r["part"] for r in rows], body["part"], "limbs")
    same([r["E"] for r in rows], body["intern_E"], "baseline")
    rerouted = [r.copy() for r in rows]
    requests(rerouted)
    require(rows == rerouted, "policy drift")
    require(res[:6] == load(raw/"pilot.json") and all(v["drift"] and
            v["drift"][0] <= .25 and v["drift"][1] <= 1 for v in res[:6]), "pilot")
    values = decode(rows, res)
    require(sum(len(r["tokens"]) for r in res) == run_info["stats"]["inputs"] == 1824,
            "total inputs")
    y, _ = answers(source, body["ids"])
    report = evaluate(rows, values, body, y)
    report.update(input_sha=input_sha, raw_sha=raw_sha, capture=run_info["stats"],
                  model=REVISION, scorer=digest(Path(__file__)), design=versions(),
                  bootstrap=dict(seed=17, draws=10000))
    dump(output, report)
    print(output.resolve())
    print("Recovery", report["localization"]["all"])
    print("Action", report["action"]["all"])
    print("Policies", {k: v["correct"] for k, v in report["policies"].items()})
    print("Upper", report["upper"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=4, type=Path)
    cli.add_argument("input_sha")
    cli.add_argument("raw_sha")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(*args.paths, args.input_sha, args.raw_sha, args.output)
