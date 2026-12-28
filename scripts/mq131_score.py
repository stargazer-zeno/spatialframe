"""Score only the audited MQ131 training panel, with per-part and cost controls.

python -B scripts/mq131_score.py MQ16 RUN AUDIT_SHA NEW_JSON
Outputs aggregate counts, recalls, paired changes, budgets and group intervals.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from mq8_data import digest
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers, SEED, REPS, paired
import mq131_audit as audit
import mq131_replay as replay
from mq131_select import PANELS, PARTS, MODELS, DESIGN

ARMS = ("M", *replay.SLOTS)
PAIRS = ("W-N", "W-S", "W-E", "E-H", "W-H", "W-M", "E-M", "H-M")
same = np.testing.assert_array_equal


def frozen(root, pin):
    folder = root/"blind"
    lock = load(folder/"audit.json", pin)
    require(lock["code"] == digest(Path(audit.__file__)) and
            lock["report"] == digest(folder/"check.json"), "independent recount")
    meta = seal(folder, lock["blind"])
    require(meta["code"] == digest(Path(replay.__file__)) and
            seal(root/"selected", meta["selected"])["plan"] == digest(DESIGN), "replay or protocol")
    seal(root/"tokens", meta["tokens"])
    return array(folder/"pred.npz"), load(folder/"budget.json")


def accuracy(pred, y):
    good = pred == y[:, None]
    def recall(v):
        mask = y == v
        return np.round(good[mask].mean(0)*100, 4).tolist() if mask.any() else None
    left, right = recall(-1), recall(1)
    balanced = None if left is None or right is None else np.round(
        (good[y == -1].mean(0)+good[y == 1].mean(0))*50, 4).tolist()
    return dict(correct=good.sum(0).tolist(), unanswered=(pred == 0).sum(0).tolist(),
                left=left, right=right, balanced=balanced)


def bias(first, second):
    """The swapped order was already converted back to right-positive."""
    aa = (first == -1) & (second == 1)
    bb = (first == 1) & (second == -1)
    same_side = (first == second) & (first != 0)
    tie = (first == 0) | (second == 0)
    same(aa.astype(int)+bb+same_side+tie, np.ones_like(first))
    return {k: v.sum(0).tolist() for k, v in
            dict(AA=aa, BB=bb, same_side=same_side, any_tie=tie).items()}


def change(v, y, pair, group=None):
    new, old = pair.split("-")
    delta = (v[new] == y[:, None]).astype(int)-(v[old] == y[:, None])
    result = dict(gain=(delta > 0).sum(0).tolist(), harm=(delta < 0).sum(0).tolist(),
                  net=delta.sum(0).tolist(), changed=(v[new] != v[old]).sum(0).tolist())
    if group is not None:
        stats = [paired(a, b, y, group) for a, b in zip(v[old].T, v[new].T, strict=True)]
        same([r["net"] for r in stats], result["net"])
        result.update(pp=[r["pp"] for r in stats], ci95_pp=[r["ci95_pp"] for r in stats])
    return result


def subset(d, y, use, ci=False):
    v = {k: d[k][use] for k in ARMS}
    labels, groups = y[use], d["group"][use]
    charge = {}
    for k in ARMS:
        if k == "M":
            fees, calls = d["base_tokens"][use], int(d["base_count"][use].sum())
        else:
            fees, calls = replay.costs(d["fees"][use], k), len(replay.SLOTS[k])*len(labels)
        charge[k] = dict(inputs=calls, tokens=fees.sum(0).tolist())
    return dict(n=len(labels), groups=len(set(groups)), left=int(sum(labels == -1)),
                right=int(sum(labels == 1)), low=bias(v["N"], v["S"]), high=bias(v["HN"], v["HS"]),
                scores={k: accuracy(z, labels) for k, z in v.items()}, budget=charge,
                changes={k: change(v, labels, k, groups if ci else None) for k in PAIRS})


def score(d, y, bills):
    panels = {}
    for p in PANELS:
        use = d[p]
        within = subset(d, y, use, True)
        parts = {k: subset(d, y, use & (d["part"] == k)) for k in PARTS}
        sizes = {k: subset(d, y, use & m) for k, m in
                 dict(same=~d["resized"], changed=d["resized"]).items()}
        v = dict(M=d["M"])
        for arm in replay.SLOTS:
            v[arm], cost, calls = replay.composite(d, use, arm)
            same(cost.sum(0), bills[p][arm]["tokens"])
            same(calls.sum(), bills[p][arm]["inputs"])
            same(v[arm][~use], d["M"][~use])
        full = dict(scores={k: accuracy(z, y) for k, z in v.items()},
                    changes={k: change(v, y, k, d["group"]) for k in PAIRS})
        for k in PAIRS:
            same(within["changes"][k]["net"], full["changes"][k]["net"])
            same(np.sum([r["changes"][k]["net"] for r in parts.values()], 0), full["changes"][k]["net"])
        panels[p] = dict(within=within, parts=parts, sizes=sizes, full=full)
    return dict(models=list(MODELS), n=len(y), groups=len(set(d["group"])), seed=SEED,
                replicates=REPS, panels=panels)


def main(source, root, pin, out):
    d, bills = frozen(root, pin)
    y, photos = answers(source, d["ids"])
    require(photos == set(d["sha"]) and len(photos) == 609, "training whitelist")
    result = score(d, y, bills)
    same(result["panels"]["D"]["full"]["scores"]["M"]["correct"], [473, 480])
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for p, r in result["panels"].items():
        print(p, {k: v["correct"] for k, v in r["within"]["scores"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(cli.parse_args()))
