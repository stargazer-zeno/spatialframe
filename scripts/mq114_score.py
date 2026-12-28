"""Score sealed two-scale decisions and exact matched-coverage controls.

python -B scripts/mq114_score.py MQ16 BLIND PIN NEW_JSON
"""
import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import MODELS, seal, load
from mq77_policy import require
from mq101_audit import paired, SEED, REPS
from mq113_score import truth
import mq114_scale as scale


def draw(delta, keep):
    """Integer counts of all subsets, by net gain relative to visual."""
    n = len(delta)
    require(0 <= keep <= n and np.isin(delta, [-1, 0, 1]).all(), "sampling")
    a, b = int(sum(delta == 1)), int(sum(delta == -1))
    out = Counter()
    for i in range(min(keep, a)+1):
        for j in range(min(keep-i, b)+1):
            ties = keep-i-j
            if ties <= n-a-b:
                out[i-j] += comb(a, i)*comb(b, j)*comb(n-a-b, ties)
    require(sum(out.values()) == comb(n, keep), "total mass")
    return out


def exact(d, key, y, arm):
    v = (d[key+"R"] == y).astype(int)
    delta = (d[key+"M"] == y).astype(int)-v
    mass = Counter({int(v.sum()): 1})
    for _, ix in scale.strata(d):
        keep = int(d["use_"+arm][ix].sum())
        require(keep == d["use_G"+arm][ix].sum(), "coverage")
        term = draw(delta[ix], keep)
        joint = Counter()
        for a, m in mass.items():
            for b, n in term.items():
                joint[a+b] += m*n
        mass = joint
    total = sum(mass.values())
    observed = int(sum(d[key+arm] == y))
    require(mass[observed] > 0, "support")
    mean = sum(a*m for a, m in mass.items())/total
    return dict(assignment_count=str(total), mean=round(mean, 6),
                observed_minus_mean=round(observed-mean, 6),
                p_at_least=round(sum(m for a, m in mass.items() if a >= observed)/total, 8),
                counts={str(a): str(m) for a, m in sorted(mass.items())})


def evaluate(d, key, y):
    p = {k: d[key+k] for k in ("R", "M", "C", "S", "A", "GC", "GA")}
    require(all(np.isin(v, [-1, 1]).all() for v in p.values()), "missing")
    np.testing.assert_array_equal(p["A"]-p["S"], p["C"]-p["M"])
    result = {}
    for name, take in (("all", np.ones(len(y), bool)), ("foot", d["part"] == "foot"),
                       ("leg", d["part"] == "leg")):
        row = dict(n=int(take.sum()), correct={k: int(sum(v[take] == y[take])) for k, v in p.items()})
        for a, b in (("C", "M"), ("S", "M"), ("A", "M"), ("A", "S"), ("M", "R"),
                     ("C", "R"), ("A", "R"), ("C", "GC"), ("A", "GA")):
            group = d["group"][take] if name == "all" else None
            row[a+"_vs_"+b] = paired(p[b][take], p[a][take], y[take], group)
        result[name] = row
    active = d["use_M"]
    attribution = {}
    masks = dict(same=d["use_A"], opposite=d["use_S"] & ~d["use_A"],
                 weak=active & np.isfinite(d["crop"]) & ~d["use_S"],
                 unavailable=active & ~np.isfinite(d["crop"]))
    np.testing.assert_array_equal(sum(masks.values()), active.astype(int))
    for k, s in masks.items():
        if s.any():
            attribution[k] = dict(n=int(s.sum()), visual=int(sum(p["R"][s] == y[s])),
                                  geometry=int(sum(p["M"][s] == y[s])),
                                  **paired(p["R"][s], p["M"][s], y[s]))
    result["M_vs_R_by_evidence"] = attribution
    result["random"] = {arm: exact(d, key, y, arm) for arm in ("C", "A")}
    return result


def frozen(root, pin):
    meta = seal(root, pin)
    require(meta["code"] == digest(Path(scale.__file__)) and
            meta["protocol"] == digest(scale.PLAN), "version")
    require(load(root/"coverage.json")["possible"], "stop before answers")
    return array(root/"decisions.npz")


def run(base, root, pin, out):
    d = frozen(root, pin)
    y = truth(base, d)
    result = dict(seed=SEED, replicates=REPS, **{key: evaluate(d, key, y) for key in MODELS})
    dump(out, result)
    for key in MODELS:
        row = result[key]["all"]
        print(key, row["correct"], row["A_vs_M"], row["A_vs_GA"])
    print(out.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "root", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    run(*vars(cli.parse_args()).values())
