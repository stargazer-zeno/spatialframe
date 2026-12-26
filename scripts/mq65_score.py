"""Score MQ65 after sealing both models. Only lower-limb training answers.

python -B scripts/mq65_score.py BASE ROOT
Outputs paired intervals, trigger accounting and accuracy by location policy.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq16_fit import require
from mq30_data import plan, labels, LOWER, components
from mq61_score import array, effects
import mq65_data
import mq65_schedule
import mq65_route
from mq65_data import check, seal, digest, KEYS, MODES
from mq65_schedule import ACTIONS, BUDGETS

FIXED = ("F", "O", "D", "H", "B", "BBh")
SELECT = (*FIXED, *(arm+"63" for arm in ACTIONS), "T251", "C251")
GAPS = dict(R63=("F", "O", "Z63", "B", "D", "BBh"), T63=("R63", "C63", "X63", "V63", "W63", "B", "F"))


def validate(root):
    for stage, mod, prev in (("data", mq65_data, None), ("schedule", mq65_schedule, "data"),
                             ("predictions", mq65_route, "schedule")):
        s = check(root/stage, mod)
        if prev:
            require(s[prev] == digest(root/prev/"seal.json"), "chain")
    for k in KEYS:
        for mode in MODES:
            p = array(root/"predictions"/(k+"_"+mode+".npz"))
            require(set(p) == set(FIXED) | {a+str(b) for a in ACTIONS for b in BUDGETS}
                    and all(v.shape == (369,) and np.isin(v, [-1, 0, 1]).all() for v in p.values()),
                    "coverage")


def tabulate(y, pred, p, c):
    rows, movement = {}, {}
    f, o = pred["F"], pred["O"]
    full = int(2*len(y))
    first = full-len(p["ix"])
    conflict = c["h"]*c["g"] == -1
    for arm, x in pred.items():
        moved = np.zeros(len(y), bool)
        if arm in FIXED:
            cost = first if arm == "O" else full
        else:
            method, budget = arm[0], int(arm[1:])
            cost = first+budget
            use = p["random" if method in "ZW" else "rank"] < budget
            moved[p["ix"]] = use & (p[method] >= 2)
        ok, good = x == y, f == y
        rows[arm] = list(map(int, [sum(ok), sum(x != f), cost, sum(ok & ~good), sum(~ok & good),
                                  sum(~ok & ~good), sum(x == 0), sum(x != o), sum(moved), sum(moved & conflict)]))
        if arm in ("T63", "T251"):
            ref = pred["R"+arm[1:]]
            require((x[~moved] == ref[~moved]).all(), "fallback changed")
            movement[arm] = dict(n=int(moved.sum()), conflicts=int(sum(moved & conflict)),
                                changed=int(sum(x != ref)), fixed=int(sum((x == y) & (ref != y))),
                                broke=int(sum((x != y) & (ref == y))),
                                hits={m: int(sum(moved & (pred[m] == y))) for m in SELECT})
    return rows, movement


def evaluate(root, key, mode, c, y):
    name = key+"_"+mode+".npz"
    pred, p = (array(root/k/name) for k in ("predictions", "schedule"))
    rows, changes = tabulate(y, pred, p, c)
    groups = dict(foot=c["part"] == "foot", leg=c["part"] == "leg", dual=c["h"] != 0,
                  fallback=c["h"] == 0, movable=c["changed"], conflict=c["h"]*c["g"] == -1)
    counts = {s: dict(n=int(mask.sum()), **{k: int(sum(mask & (pred[k] == y))) for k in SELECT})
              for s, mask in groups.items()}
    intervals = {a: effects(dict(G=pred[a], **{k: pred[k] for k in others}), y,
                            c["group"], np.ones(len(y), bool)) for a, others in GAPS.items()}
    return dict(rows=rows, counts=counts, movement=changes, effects=intervals)


def gate(result):
    rec = result["hash"]
    rows = rec["rows"]
    ci = rec["effects"]
    return dict(cost=dict(interval=ci["R63"]["F"]["ci"][0] >= -2,
                random=all(r["rows"]["R63"][1] < r["rows"]["Z63"][1] for r in result.values())),
                location=dict(interval=all(ci["T63"][s]["ci"][0] > 0 for s in ("R63", "C63")),
                baselines=all(rows["T63"][0] >= rows[k][0] for k in ("B", "V63", "W63", "X63")),
                parts=all(rec["counts"][s]["T63"] >= rec["counts"][s]["R63"] for s in LOWER),
                palettes=all(result[s]["rows"]["T63"][0] >= result[s]["rows"]["R63"][0]
                             for s in ("red", "blue"))))


def run(base, root):
    validate(root)
    c = array(root/"data/common.npz")
    public, idx, _, parts = plan(base)
    ids = np.flatnonzero(np.isin(parts, LOWER))
    np.testing.assert_array_equal(c["ids"], ids)
    np.testing.assert_array_equal(c["group"], components(public, idx)[ids])
    np.testing.assert_array_equal(c["part"], parts[ids])
    y = labels(idx, LOWER)[ids]
    models, checks = {}, {}
    for k in KEYS:
        result = {s: evaluate(root, k, s, c, y) for s in MODES}
        checks[k] = gate(result)
        models[k] = result
        print(k, {n: result["hash"]["rows"][n][:2] for n in SELECT})
        print(k, result["hash"]["effects"]["R63"]["F"], checks[k])
    out = root/"score"
    out.mkdir()
    advance = {s: all(all(checks[k][s].values()) for k in KEYS) for s in ("cost", "location")}
    dump(out/"results.json", dict(models=models, checks=checks, advance=advance,
         columns=["correct", "different_F", "inputs", "gain_F", "hurt_F", "both_wrong_F",
                  "unanswered", "different_O", "moved", "moved_conflict"]))
    seal(out, __file__, predictions=digest(root/"predictions/seal.json"))
    print(out/"results.json", advance)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
