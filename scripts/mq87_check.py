"""Audit MQ87 from raw color scores, joints and preselected training references.

python -B scripts/mq87_check.py SELECTION PANEL POSE CAPTURE BLIND RESULTS_JSON NEW_JSON
"""
import argparse
from collections import Counter
from pathlib import Path
import math

import numpy as np
from mq8_data import dump, digest, read
from mq77_inputs import MODELS, load, seal
from mq77_policy import require
from mq61_score import array
from mq84_check import difference, polarity
from mq86_check import verify_effects


def reconstruct(row, joints, shape):
    w, h = shape
    def ok(p):
        return p[2] >= .5 and 0 <= p[0] < w and 0 <= p[1] < h
    ab = row["arms"]
    qa, qb = ab["D"]["scores"]
    direct = polarity((qa[1]-qa[0]+qb[0]-qb[1])/2)
    pts = joints[9:11]
    one = [i for i in (0, 1) if ok(pts[i])]
    pred = dict.fromkeys("NRELDFBJ", direct)
    if len(one) == 1:
        pred.update(dict.fromkeys("NRELFBJ", 2*one[0]-1))
    if len(one) != 2 or pts[0][0] == pts[1][0]:
        require(set(ab) == {"D"}, "fallback")
        return pred, None
    mapping = 1 if pts[0][0] < pts[1][0] else -1
    xy = sorted(p[:2] for p in pts)
    elbows = joints[7:9]
    elbow = -1
    if all(map(ok, elbows)):
        def dist(swap):
            return sum(math.dist(elbows[j][:2], xy[j ^ swap]) for j in (0, 1))
        elbow = 1 if dist(0) < dist(1) else -1
    for k in "NREL":
        red, blue = ab[k]["scores"]
        a = polarity((difference(red)-difference(blue))/2)
        pred[k] = mapping*a
        if k == "N":
            pred["F"], pred["J"] = -a, elbow*a
    return pred, (mapping, xy)


def verify(table, raw, joints, refs, data):
    trial = []
    lookup = {}
    paths = {False: Counter(), True: Counter()}
    for i, (r, joint, t) in enumerate(zip(raw, joints, refs, strict=True)):
        require(r["i"] == joint["i"] == i and t["sha"] == joint["sha"], "record order")
        z, pair = reconstruct(r, joint["joints"], t["size"])
        target = 2*t["y"]-1
        hand = int(t["wrists"][0][0] > t["wrists"][1][0])
        action = hand if target == -1 else 1-hand
        lookup[t["noun"], action, hand] = i
        for k, value in z.items():
            require(value == data[k][i], "different policy")
        trial.append({k: int(a == target) for k, a in z.items()})
        if pair:
            estimated, pts = pair
            def distances(j):
                return [math.dist(a, b) for a, b in zip(pts, t["wrists"][::j])]
            norm, rev = distances(1), distances(-1)
            actual = polarity(sum(rev)-sum(norm))
            if not actual:
                continue
            tight = max(norm if actual > 0 else rev) < .5*math.dist(*t["wrists"])
            for strict, counts in paths.items():
                if strict and not tight:
                    continue
                counts["n"] += 1
                counts["wrist"] += int(estimated == actual)
                for k in "NREL":
                    if z[k] == target:
                        counts[k+("both" if estimated == actual else "cancel")] += 1
                    counts[k+"action"] += int(z[k]*estimated == actual*target)
    groups = np.array([t["noun"] for t in refs])
    require(len(lookup) == len(raw) == 68 and len(set(groups)) == 17, "factorial")
    hits = {k: np.array([row[k] for row in trial]) for k in trial[0]}
    for k, arr in hits.items():
        summary = table["agents"][k]
        require(sum(arr) == summary["correct"], "total")
        c = Counter()
        for g in set(groups):
            a, b, x, y = (arr[lookup[g, i, j]] for i in range(2) for j in range(2))
            c.update(action=a*x+b*y, order=a*b+x*y, both=a*y+b*x, all_four=a*b*x*y)
        require(c.pop("all_four") == summary["all_four"] and dict(c) == summary["paired"], "joint")
    for tight, counts in paths.items():
        result = table["paths"]["located" if tight else "matched"]
        require(result["n"] == counts["n"] and result["wrist"] == counts["wrist"], "coverage")
        for k in "NREL":
            for metric in ("action", "both", "cancel"):
                require(result["agents"][k][metric] == counts[k+metric], "matched paths")
    diffs = {label: hits[label[0]]-hits[label[-1]] for label in table["effects"]}
    n = verify_effects(groups, diffs, table["effects"])
    return dict(intervals=n, decisions=sum(map(len, hits.values())), groups=len(set(groups)),
                matched=paths[False]["n"], located=paths[True]["n"])


def run(selection, panel, pose, cap, blind, results, out):
    stats = load(results)
    seal(blind, stats["predictions"])
    pins = load(blind/"cost.json")
    initial = load(selection/"initial.json")
    require(len({r["sha"] for r in initial}) == 68 and not load(panel/"seal.json")["rejected"],
            "original set required for this audit")
    answers = load(panel/"answers.json")
    for a, b in zip(initial, answers, strict=True):
        require(all(a[k] == b[k] for k in ("sha", "y", "h", "wrists", "noun")), "selection")
    joints = load(pose/"joints.json")
    report = {}
    for k in MODELS:
        seal(cap/k, pins[k]["seal"])
        report[k] = verify(stats["models"][k], read(cap/k/"scores.jsonl"), joints, initial,
                           array(blind/(k+".npz")))
        print(k, report[k])
    dump(out, dict(summary=report, results=digest(results)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=7)
    run(*parser.parse_args().paths)
