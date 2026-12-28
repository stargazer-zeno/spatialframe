"""Recount MQ107 votes from packed foreground, raw detections and old contact references.

python -B scripts/mq107_check.py RUN MQ106 MQ88 MQ105 NEW_JSON
Only post-scoring diagnostics. Report aggregate gains separately on single and split masks.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import PAIR, REGISTRY
from mq107_detect import INPUT
from mq107_read import RAW


def choice(box, hands, mask):
    """Distance transform and direct pixel slicing for S and C."""
    import cv2
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    c = np.zeros_like(mask)
    for x, y, w, h, _ in stats[1:]:
        c[y:y+h, x:x+w] = 1
    centers = np.reshape(np.array([box]+hands, float), (3, 2, 2)).mean(axis=1)
    l, r = np.linalg.norm(centers[1:]-centers[0], axis=1)
    d = 0 if abs(l-r) <= 1920e-10 else (1 if r < l else -1)
    coords = np.rint(np.asarray(hands)/4).astype(int)
    votes = {"D": d}
    for k, foreground in (("C", c), ("S", mask)):
        near = cv2.distanceTransform(1-foreground, cv2.DIST_L2, 3) <= 3
        a, b = [near[y:v+1, x:u+1].mean() for x, y, u, v in coords]
        votes[k] = d if abs(a-b) <= 1e-10 else int(np.sign(b-a))
    return n-1, votes


def hit(box, refs, gold):
    """Check the selected box directly against the gold and alternative hand."""
    b = np.asarray(box)
    r = np.asarray(refs)
    area = np.prod(b[2:]-b[:2])
    inter = np.maximum(0, np.minimum(b[2:], r[:, 2:])-np.maximum(b[:2], r[:, :2])).prod(axis=1)
    score = inter/(area+(r[:, 2:]-r[:, :2]).prod(axis=1)-inter)
    expected = int(gold == 1)
    return bool(score[expected] >= .5 and score[expected] > score[1-expected])


def run(folder, prior, old, groups, out):
    import cv2
    import json
    cv2.setNumThreads(1)
    report = load(folder/"results.json")
    pairs = load(groups/"contact/pairs.json", PAIR)
    rows = load(old/"data/rows.json", REGISTRY)
    seal(prior/"visor", INPUT)
    seal(prior/"visor_raw", RAW)
    seal(folder/"given", report["given"])
    info = seal(folder/"auto", report["auto"])
    seal(folder/"hands_raw", info["raw"])
    boxes = [json.loads(line) for line in (folder/"hands_raw/raw.jsonl").read_text().splitlines()]
    base = load(prior/"visor/prompts.json")
    links = load(prior/"visor/join.json")
    fixed = load(folder/"given/votes.json")
    votes = load(folder/"auto/votes.json")
    table, counts, sizes, reasons = {}, Counter(), [], Counter()
    with (prior/"visor_raw/masks.bin").open("rb") as f:
        for raw, p, h, g, a in zip(boxes, base, links, fixed, votes, strict=True):
            require(raw["sha"] == p["sha"] == a["sha"] == g["sha"], "image")
            i, j = key = h["i"], h["j"]
            y = rows[i]["gold"][j]
            refs = h["hands"]
            m = np.unpackbits(np.frombuffer(f.read(16200), np.uint8)).reshape(270, 480)
            for item in (g, a):
                if item["hands"]:
                    n, v = choice(p["box"], item["hands"], m)
                    require(n == item["parts"] and all(item["votes"][k] == val for k, val in v.items()),
                            "distance recount")
            pool = raw["boxes"]
            if a["hands"]:
                require(sorted(pool[:2]) == sorted(a["hands"]), "first two")
            hits = [hit(b, refs, y) for b in pool]
            other = [hit(b, refs, -y) for b in pool]
            result = dict(first_two=len(pool) >= 2 and any(hits[:2]), any_box=any(hits),
                          both_in_pool=any(hits) and any(other), any_with_two=len(pool) >= 2 and any(hits))
            if len(pool) < 2:
                reasons["insufficient"] += 1
            elif any(hits[:2]):
                reasons["reachable"] += 1
            elif any(hits):
                reasons["later_only"] += 1
            else:
                reasons["absent"] += 1
            if pool:
                r = np.asarray(refs[int(y == 1)])
                b = np.asarray(pool)
                area = (b[:, 2:]-b[:, :2]).prod(axis=1)
                size = (r[2:]-r[:2]).prod()
                overlap = np.maximum(0, np.minimum(b[:, 2:], r[2:])-np.maximum(b[:, :2], r[:2])).prod(axis=1)
                idx = int(np.argmax(overlap/(size+area-overlap)))
                if not any(hits):
                    sizes.append(float(area[idx]/size))
                    if overlap[idx] >= .8*area[idx] and area[idx] < .5*size:
                        counts["mostly_inside_and_small"] += 1
                    elif overlap[idx] >= .8*size and area[idx] > 2*size:
                        counts["mostly_covering_and_large"] += 1
                    else:
                        counts["other"] += 1
            for k, slot in a["votes"].items():
                result[k] = bool(slot and hit(a["hands"][int(slot > 0)], refs, y))
                result["given_"+k] = g["votes"][k] == y
            result["single"] = g["parts"] == 1
            table[key] = result
        require(not f.read(1), "binary length")
    require(len(table) == 764, "frame count")
    units = [[table[tuple(q)] for q in pair] for pair in pairs if all(tuple(q) in table for q in pair)]
    require(len(units) == 382, "missing pairs")
    def totals(subset):
        return {k: sum(all(v[k] for v in group) for group in subset)
                for k in next(iter(table.values())) if k != "single"}
    allpairs = totals(units)
    individual = totals([[v] for v in table.values()])
    for level, rec in (("pairs", allpairs), ("queries", individual)):
        for name, prefix in (("selected", ""), ("given_complete", "given_")):
            for k, val in report["metrics"][name][level]["hits"].items():
                require(rec[prefix+k] == val, "tally")
    subgroups = {}
    for n in range(3):
        subset = [pair for pair in units if sum(not r["single"] for r in pair) == n]
        subgroups[n] = dict(n=len(subset), hits=totals(subset))
    output = dict(queries=individual, pairs=allpairs, by_multi_frame_count=subgroups,
                  availability=dict(reasons), unmatched_size_bins=dict(counts),
                  unmatched_median_ratio=float(np.median(sizes)) if sizes else None,
                  results=digest(folder/"results.json"))
    dump(out, output)
    print(out.resolve(), allpairs, individual, reasons, counts, output["unmatched_median_ratio"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=5)
    run(*parser.parse_args().paths)
