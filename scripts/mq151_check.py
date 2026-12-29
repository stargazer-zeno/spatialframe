"""Check MQ151 counts directly from actions and the training references.

python -B scripts/mq151_check.py RUNS TRIAL
TRIAL contains inputs, fit and results.json. No fitting or policy selection.
"""
import argparse
from pathlib import Path
import json

import numpy as np

from mq77_policy import require
from mq77_inputs import load, MODELS, seal
from mq106_inputs import PAIR, REGISTRY
from mq107_score import match
from mq107_detect import INPUT
from mq108_check import object_ok
from mq90_score import LOCKED
from mq90_auto import LABELS
from mq101_audit import answers
from mq150_data import run, array, same


def recount(items, policies, refs, panel, model, pairs=None):
    for arm, metrics in panel["arms"].items():
        hits = []
        for x, actions, (target, valid) in zip(items, policies, refs, strict=True):
            j, vote = actions[arm]
            slot = vote or x.get("fallback", [0])[model]
            box = x["boxes"][j] if j is not None else None
            obj, hand = object_ok(box, target), slot in valid
            hits.append((obj, hand, obj and hand))
        same(np.sum(hits, axis=0), metrics["hits"])
        if pairs is not None:
            count = sum(all(i is not None and hits[i][-1] for i in pair) for pair in pairs)
            require(count == panel["paired"]["hits"][arm], "joint pair count")
        require(metrics["gain"]-metrics["harm"] == metrics["hits"][2]-panel["arms"]["A"]["hits"][2],
                "conservation")


def main(root, trial):
    result = json.loads((trial/"results.json").read_text())
    seal(trial/"inputs", result["inputs"])
    require(seal(trial/"fit", result["predictions"])["inputs"] == result["inputs"], "input identity")
    items = load(trial/"inputs/inputs.json")
    predictions = load(trial/"fit/answers.json")
    reg = load(run(root, "88_binding")/"data/rows.json", REGISTRY)
    pairs = load(run(root, "105_probe")/"contact/pairs.json", PAIR)
    old = run(root, "106_masks")/"visor"
    seal(old, INPUT)
    ref, ix = [], {}
    for i, (x, link, box) in enumerate(zip(items["visor"], load(old/"join.json"),
                                          load(old/"prompts.json"), strict=True)):
        require(x["sha"] == box["sha"], "VISOR identity")
        a, b = link["i"], link["j"]
        ix[a, b] = i
        y = reg[a]["gold"][b]
        slots = match(x["region"], link["hands"])[0]
        ref.append((box["box"], [s for s, t in zip((-1, 1), slots) if t == y]))
    keys = [[ix.get(tuple(q)) for q in pair] for pair in pairs]
    require(len(keys) == 397 and len(ix) == 764, "VISOR denominator")
    recount(items["visor"], predictions["visor"], ref, result["visor"], 0, keys)
    src = run(root, "90_grounding")
    seal(src/"locked", LOCKED)
    hico = {v["sha"]: (v["obj"], [t["y"]]) for v, t in zip(load(src/"locked/evidence.json"),
            load(src/"corrected/labels.json", LABELS), strict=True)}
    for k in ("source", "transfer", "crossed"):
        refs = [hico[x["sha"]] for x in items[k]]
        for m, name in enumerate(MODELS):
            recount(items[k], predictions[k], refs, result[k][name], m)
    z = array(trial/"inputs/mirror.npz")
    gold, _ = answers(run(root, "16_body"), z["ids"])
    for k, mask in array(trial/"fit/switch.npz").items():
        pred = np.where(mask, z["D"], z["Full"])
        same((pred == gold[:, None]).sum(0), result["mirror"][k]["correct"])
    for i, specific in enumerate(([1], [2], [3, 4, 5])):
        columns = [0, *specific, 6, 7, 8, 9, 10]
        masks = []
        for k, v in z.items():
            if k.startswith("cost_"):
                masks.append((v[:, columns] <= z["cost_Full"][:, columns]).all(1)
                             & (z[k[5:]][:, i] == gold))
        require(int(np.any(masks, axis=0).sum()) == result["mirror"]["budget"][i], "budget ceiling")
    print("VISOR actions and pairs, HICO actions and MirrorQA budget checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    main(args.root, args.trial)
