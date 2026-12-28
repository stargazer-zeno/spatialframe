"""Recount MQ117 from original poses and MQ116 decisions, checking all random masses.

python -B scripts/mq117_audit.py MQ16 MQ33 MQ116 RUN RESULTS_SHA NEW
Only the aggregate audit receipt may be published. Uses the same training keys.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path

import numpy as np

from mq8_data import read, dump, digest
from mq31_chains import endpoints, extract
from mq39_track import link, unique
from mq61_score import array
from mq77_inputs import seal, load
from mq77_policy import require
from mq105_prepare import SOURCES
from mq113_score import truth
from mq114_audit import counts
from mq117_select import OLD

MODELS = ("q4", "q8", "iv")
same = np.testing.assert_array_equal


def reselect(folder, old):
    seal(folder/"data", SOURCES["lower"])
    raw, diag = [read(folder/"data"/(name+".jsonl")) for name in ("raw", "diagnostics")]
    order, weak, states = [], [], []
    for i, (r, info) in enumerate(zip(raw, diag, strict=True)):
        if not old["side"][i]:
            order.append(None)
            weak.append(None)
            states.append("off")
            continue
        size = r["boxes"][0][2:]
        part, side = old["part"][i], int(old["side"][i] > 0)
        full, *alternates = r["joints"]
        j, _ = unique([None]+[link(full, p, size) for p in alternates], info["people"])
        def center(p, k):
            x, y = endpoints(extract(p, size, "coco133"), part)
            return np.mean([x[k], y[k]], axis=0) if x[k] and y[k] else None
        ref = center(full, side)
        require(ref is not None and center(full, 1-side) is None, "reconstructed side")
        state, dist = 2, 0.
        if j is not None:
            candidates = [center(alternates[j-1], k) for k in (side, 1-side)]
            d = [np.linalg.norm(ref-v)/np.linalg.norm(size) if v is not None else np.inf
                 for v in candidates]
            if d[0] < d[1] and d[0] <= .05:
                state, dist = 3, d[0]
            else:
                state = 0 if d[1] < d[0] and d[1] <= .05 else 1
        states.append(("conflict", "lost", "unlinked", "stable")[state])
        key = sha256(f"MQ117/17/{old['ids'][i]}".encode()).digest()
        order.append((state, -dist, key))
        def conf(k):
            x, y, s = full[k]
            return s if 0 <= x < size[0] and 0 <= y < size[1] else -1
        n = 17+3*side
        val = (min(conf(n+2), max(conf(n), conf(n+1))) if part == "foot"
               else min(conf(13+side), conf(15+side)))
        weak.append((val, key))
    pool = old["side"] != 0
    groups = [np.flatnonzero(pool & (old["part"] == p)) for p in ("foot", "leg")]
    masks = {"B": pool & old["question"]}
    for arm, rule in (("A", order), ("C", weak)):
        take = np.zeros_like(pool)
        for group, k in zip(groups, (6, 7), strict=True):
            take[sorted(group, key=rule.__getitem__)[:k]] = True
        masks[arm] = take
    return masks, groups, np.array(states)


def distribution_check(diff, groups, selected, distributions):
    # Encode a pair into one integer so the independent row DP can count it.
    # A subset of size 13 changes the second coordinate by at most 13.
    encoded = diff[:3].sum(0)*100+diff[3]
    total = math.comb(24, 6)*math.comb(20, 7)
    for label, mass, group in (("random", total, groups),
                               ("boundary", 20, [np.flatnonzero(selected["A"] & ~selected["tie"]),
                                                 np.flatnonzero(selected["tie"])])):
        report = distributions[label]
        require(report["assignments"] == mass, "assignments")
        for key, row in zip((*MODELS, "fewer_joint", "joint"), [*diff, encoded], strict=True):
            options = counts(group, row, selected["A"])
            require(sum(options.values()) == mass, "total integer mass")
            if key == "joint":
                out = {f"{round(v/100)},{v-100*round(v/100)}": n for v, n in options.items()}
            else:
                out = {str(v): n for v, n in options.items()}
                expect = sum(sum(row[g])*sum(selected["A"][g])/len(g) for g in group)
                require(abs(report[key]["mean"]-expect) < 1e-6, "expected value")
            require(out == report[key]["counts"], "distribution")
    # Direct enumeration of all boundary lists, without using either distribution function.
    check = Counter()
    for subset in combinations(np.flatnonzero(selected["tie"]), 3):
        s = selected["A"] & ~selected["tie"]
        s[list(subset)] = True
        check[f"{int(diff[:3, s].sum())},{int(diff[3, s].sum())}"] += 1
    require(dict(check) == distributions["boundary"]["joint"]["counts"], "tie alternatives")
    return total


def main(source, lower, last, run, pin, out):
    require(not out.exists(), "existing receipt")
    res = load(run/"results.json", pin)
    meta = seal(run/"blind", res["blind"])
    seal(run/"selected", meta["selection"])
    seal(last/"blind", OLD)
    old, d = [array(path) for path in (last/"blind/decisions.npz", run/"blind/votes.npz")]
    masks, groups, states = reselect(lower, old)
    for name in ("ids", "group", "part", "side"):
        same(old[name], d[name])
    same(states, d["state"])
    for k in masks:
        same(masks[k], d[k])
    same(d["tie"], (states == "unlinked") & (old["part"] == "foot"))
    y = truth(source, old)
    z = {a: np.array([old[k+"_"+a] for k in MODELS]) for a in ("K", "V", "P")}
    direct = np.stack([old["q4_D"], old["q8_D"], old["D"]])
    budget = load(run/"blind/budget.json")["budgets"]
    start = load(last/"blind/budget.json")["budgets"]
    for a, use in masks.items():
        result = z["V"].copy()
        result[:, use] = direct[:, use]
        z[a] = result
        for k in MODELS[:2]:
            require(budget[k][a] == start[k]["V"]+2*sum(use), "Qwen inputs")
        cost = start["iv"]["V"].copy()
        for i in np.flatnonzero(use):
            cost["inputs"] += 2
            cost["tiles"] += 2*int(old["tiles"][i])
            cost["encoded_tiles"] += int(old["tiles"][i])
            cost["tokens"] += int(old["cost_D"][i])
        require(cost == budget["iv"][a], "tile reuse")
    for a, values in z.items():
        same(values, np.array([d[k+"_"+a] for k in MODELS]))
    for name, panel in res["panels"].items():
        if name == "all":
            ix = np.ones(len(y), bool)
        elif name in ("foot", "leg", "pool"):
            ix = (states != "off") & ((old["part"] == name) | (name == "pool"))
        else:
            ix = states == name
        require(sum(ix) == panel["n"], "panel")
        for a, values in z.items():
            v = values[:, ix]
            hits = v == y[ix]
            row = panel["scores"][a]
            same(row["correct"], hits.sum(1))
            same(row["unanswered"], (v == 0).sum(1))
            require(sum(hits.sum(0) == 0) == row["failed_together"] and
                    sum(hits.sum(0) == 3) == row["correct_together"] and
                    sum((v != 0).all(0) & ~hits.any(0)) == row["wrong_side_together"], "joint summary")
    for name, record in res["paired"].items():
        a, b = name.split("-")
        for j, key in enumerate((*MODELS, "fewer_joint")):
            new, prev = ((z[arm][j] == y if j < 3 else (z[arm] == y).any(0)) for arm in (a, b))
            require(record[key]["gain"] == sum(new & ~prev) and
                    record[key]["harm"] == sum(prev & ~new), "paired results")
    new, prev = direct == y, z["V"] == y
    diff = np.vstack((new.astype(int)-prev, new.any(0).astype(int)-prev.any(0)))
    mass = distribution_check(diff, groups, d, res)
    check = dict(results=pin, code=digest(Path(__file__)), decisions=int(sum(v.size for v in z.values())),
                 panels=len(res["panels"]), paired_cells=4*len(res["paired"]), allocations=mass,
                 distributions=10, boundary_lists=20)
    dump(out, check)
    print(check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("lower", type=Path)
    cli.add_argument("last", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
