"""Independent MQ85 reconstruction from raw text, color channels and paired groups.

python -B scripts/mq85_check.py MQ16 MQ58 MQ60 MQ61 MQ83 MQ84 CAPTURE BLIND RESULTS_JSON NEW_JSON
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from mq8_data import dump, digest, read
from mq61_score import array
from mq77_inputs import MODELS, load, seal
from mq77_policy import require
from mq83_score import targets
from mq84_check import polarity, difference, statistics
from mq84_views import PANELS
from mq85_score import AGENTS, COMPARISONS
from mq85_views import history


def choices(record, old, template):
    """Deduce fixed phrase groups from text digests, independently of alpha's slot."""
    outputs = {k: [] for k in AGENTS if k != "direct"}
    first = "Red marks the person's alpha hand. Blue marks the person's beta hand."
    second = "Red marks the person's beta hand. Blue marks the person's alpha hand."
    table = {sha256(template.format(line).encode()).hexdigest(): name
             for line, name in ((first, "A"), (second, "B"))}
    four = []
    for k in ("N", "R", "U", "V"):
        for j, scores in enumerate(record["arms"][k]["scores"]):
            val = (1-2*j)*difference(scores)
            outputs[k].append(val)
            if k in ("N", "R"):
                outputs["M"].append(val)
                outputs[table[record["prompts"][k][j]]].append(val)
                four.append(polarity(val))
            else:
                outputs["C"].append(val)
    for k in ("L", "E", "X"):
        for j, scores in enumerate(old["arms"][k]["scores"]):
            val = (1-2*j)*difference(scores)
            outputs[k].append(val)
            if k != "L":
                outputs["P"].append(val)
    require(all(len(x) == (4 if k in "MCP" else 2) for k, x in outputs.items()), "coverage")
    return {k: polarity(sum(x)/len(x)) for k, x in outputs.items()}, four


def check_effects(report, y, preds, group):
    correct = {k: (preds[k] == y).astype(int)*2 for k in AGENTS}
    for key in ("NR", "AB", "UV"):
        correct[key] = (correct[key[0]]+correct[key[1]])//2
    for name, v in correct.items():
        require(report["cells"]["full"]["hits"][name] == v.sum()/2, "total")
    for a, b in COMPARISONS:
        delta = correct[a]-correct[b]
        target = report["contrasts"][a+"-"+b]
        require(target["net"] == delta.sum()/2 and target["positive"] == delta[delta > 0].sum()/2
                and target["negative"] == -delta[delta < 0].sum()/2, "net")
        # Split a full win into two identical half-wins. Preserve group membership.
        splits = np.column_stack((np.sign(delta), delta-np.sign(delta))).ravel()
        stats = dict(gain=round(2*target["positive"]), harm=round(2*target["negative"]),
                     net=round(2*target["net"]), ci=target["ci"])
        statistics(np.repeat(group, 2), splits, stats)


def audit(raw, old, data, prior, rows, panel, key, y, report):
    from mq57_capture import SUFFIX
    from mq84_views import requests
    state, h = prior["state"], prior["hand"]
    answer = np.where(abs(state) == 1, state, data["direct"])
    preds = {k: answer.copy() for k in AGENTS}
    preds["direct"] = data["direct"]
    use = np.flatnonzero(state == 3)
    for j, (i, rec) in enumerate(zip(use, raw, strict=True)):
        which = rec["index"]
        r = rows[which]
        require(rec["i"] == i == r["i"] and r["panel"] == panel and r["h"] == h[i], "binding")
        base = requests(r)[0]["L"][0][1]
        require(base.endswith(SUFFIX), "question")
        prefix = base[:-len(SUFFIX)].replace("{", "{{").replace("}", "}}")
        options, grid = choices(rec, old[which], prefix+"\n{}"+SUFFIX)
        for k, action in options.items():
            preds[k][i] = h[i]*action
        np.testing.assert_array_equal(grid, data["grid"][j])
    for k in AGENTS:
        np.testing.assert_array_equal(preds[k], data[k])
    check_effects(report, y, preds, prior["group"])
    for pair in ("AB", "NR", "UV"):
        a, b = (preds[k][use] for k in pair)
        s = report["stability"][pair]
        require(s["both"] == sum((a == y[use]) & (b == y[use]))
                and s["both_wrong"] == sum((a == -y[use]) & (b == -y[use]))
                and s["flips"] == sum(a*b < 0), "partition")
    nr = report["stability"]["NR"]
    if not nr["tied"]:
        require(2*report["contrasts"]["M-NR"]["net"] == 2*nr["resolved"]-nr["flips"], "bound")
    print(panel, key, len(use), "matched", len(COMPARISONS), "effects")
    return dict(pairs=len(use), decisions=len(y)*len(AGENTS), intervals=len(COMPARISONS))


def run(a, mid, last, old, archive, prev, cap, blind, scores, out):
    result = load(scores)
    seal(blind, result["predictions"])
    cost = load(blind/"cost.json")
    rows = load(prev/"data/views.json")
    gold = targets(a, mid, last, old, archive/"blind")
    panels = {}
    for key in MODELS:
        seal(cap/key, cost[key]["seal"])
        records = read(cap/key/"scores.jsonl")
        prior = history(prev, key)
        for name in PANELS:
            d = array(blind/f"{name}_{key}.npz")
            meta = array(archive/f"blind/{name}.npz")
            raw = [r for r in records if r["panel"] == name]
            x = audit(raw, prior, d, meta, rows, name, key, gold[name], result["panels"][name][key])
            panels.setdefault(name, {})[key] = x
    dump(out, dict(results=digest(scores), panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=10)
    run(*parser.parse_args().paths)
