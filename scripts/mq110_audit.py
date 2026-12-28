"""Post-score audit. Recount HICO wrist events and decompose residual errors.

python -B scripts/mq110_audit.py MQ90 BLIND RESULTS NEW_JSON
Read the post-hoc scope in review.md. No new predictions are fitted.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED
from mq110_select import DINO, MODES, SOURCES, detector


def overlap(b, target):
    if b is None:
        return False
    x, y, r, t = b
    a, d, e, f = target
    common = max(0, min(r, e)-max(x, a))*max(0, min(t, f)-max(y, d))
    return 3*common >= (r-x)*(t-y)+(e-a)*(f-d)


def wrist(v, b, default):
    x, y, r, t = b
    costs = []
    for u, w, _ in v:
        dx, dy = u-min(r, max(x, u)), w-min(t, max(y, w))
        costs.append((dx*dx+dy*dy, (2*u-x-r)**2+(2*w-y-t)**2))
    a, b = costs
    return default if a == b else (1 if b < a else -1)


def classify(routed, hit, covered):
    if not routed:
        return "fallback"
    return "hit" if hit else "pool" if covered else "absent"


def assess(records, stats, model):
    counts, failures, alternate, joint, fixed, table = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    eligible = 0
    for r, v, z, c, y in records:
        require(v["sha"] == r["sha"] == z["sha"] == c["sha"], "identity")
        fallback = r[model]["L"]
        routed = r["state"] == 3 and z["top"] == 0
        require(routed == c["enabled"], "route")
        boxes = z["boxes"] or [None]
        hits = [overlap(b, v["obj"]) for b in boxes]
        sides = [wrist(v["wrists"], b, fallback) if routed else fallback for b in boxes]
        for src in SOURCES:
            for mode in MODES:
                j = c["picks"][src][mode] or 0
                require(not j or (routed and c["regions"][src]), "illegal intervention")
                for k, event in enumerate((hits[j], sides[j] == y, hits[j] and sides[j] == y)):
                    counts[src, mode, k] += event
        if r["panel"] != "transfer":
            continue
        p = c["picks"]["pose"]["P"] or 0
        if sides[p] != y:
            group = classify(routed, hits[p], any(hits))
            failures[group] += 1
            if c["regions"]["pose"]:
                alternate[group] += y in sides
                joint[group] += any(h and s == y for h, s in zip(hits, sides, strict=True))
        for control in "LEN":
            correct = r[model][control] == y
            fixed[control+"F"] += correct and hits[0]
            fixed[control+"P"] += correct and hits[p]
        if hits[p] and routed:
            eligible += 1
            key = ("1" if sides[p] == y else "0")+("1" if r[model]["N"] == y else "0")
            table[key] += 1
    for src in SOURCES:
        for mode in MODES:
            require(stats["wrist"][src][mode]["count"] == [counts[src, mode, k] for k in range(3)],
                    "independent counts")
    if records[0][0]["panel"] == "transfer":
        summary = stats["wrist"]
        best = summary["pose"]["P"]["count"][1]
        require(sum(failures.values()) == len(records)-best and
                sum(alternate.values())+best == summary["upper"]["pose"][1], "ceiling")
        return dict(errors=dict(failures), repair_side=dict(alternate), repair_joint=dict(joint),
                    fixed_joint=dict(fixed), hit_routed=eligible, wrist_neutral=dict(table))


def audit(prev, blind, results, out):
    data = load(results)
    seal(prev/"locked", LOCKED)
    seal(prev/"replay", DINO)
    seal(blind, data["pins"]["choices"])
    records = [(r, v, z, c, t["y"]) for r, v, z, c, t in zip(
        load(prev/"locked/decisions.json"), load(prev/"locked/evidence.json"),
        load(prev/"replay/decisions.json"), load(blind/"choices.json"),
        load(prev/"corrected/labels.json", LABELS), strict=True)]
    output = {}
    for tag, stats in data["panels"].items():
        subset = [x for x in records if x[0]["panel"] == tag]
        for m in MODELS:
            review = assess(subset, stats[m], m)
            if review:
                output[m] = review
    require(len(records) == 422 and set(output) == set(MODELS), "incomplete")
    dump(out, dict(transfer=output, inputs=digest(results), code=digest(Path(__file__)),
                   scope=digest(detector.PLAN.with_name("review.md")),
                   photos=len(records), wrist_comparisons=len(records)*len(SOURCES)*len(MODES)*len(MODELS)))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=4)
    audit(*parser.parse_args().paths)
