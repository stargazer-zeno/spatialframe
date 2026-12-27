"""Decompose MQ88's contour controls on the same frozen 40 quartets.

python -B scripts/mq88_shapes.py DATA AUDIT TRAIN_TREE TRAIN_JSON PROBE NEW
No RGB input. Keep the per-query contour results in the private run folder.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq75_data import require, raster
from mq75_contact import rectangle
from mq88_audit import load, flatten
from mq88_data import sign

SUMMARY = "807cc07d0af64629b86106eb31e918f6b2ce59959357385ee816a03a8758fe28"


def select(features, fallback):
    diff = sign(features[1] - features[0])
    return diff or fallback


def decide(frame, r):
    import cv2
    from mq8_contacts import box
    from mq8_visor import center
    entities = {a["id"]: a for a in frame["annotations"]}
    hands = [a for a in entities.values() if a["name"] in {"left hand", "right hand"}]
    hands.sort(key=lambda a: center(box(a)))
    require(len(hands) == 2 and [center(box(a)) for a in hands] == r["hands"], "hands")
    targets = [entities[h["in_contact_object"]] for h in hands]
    names = [t["name"].strip().casefold() for t in targets]
    masks = {"B": rectangle, "H": raster}
    inside = {k: [f(h).astype(bool) for h in hands] for k, f in masks.items()}
    pred = {k: [] for k in ("BB", "BH", "HB", "HH")}
    for j, t in enumerate(r["targets"]):
        i = names.index(t["name"])
        require(2*i-1 == r["gold"][j] and center(box(targets[i])) == t["point"], "link")
        for v, f in masks.items():
            near = cv2.distanceTransform(1 - f(targets[i]), cv2.DIST_L2, 3) <= 3
            for h, pair in inside.items():
                value = [np.count_nonzero(near & m)/np.count_nonzero(m) for m in pair]
                pred[h+v].append(select(value, r["near"][j]))
    require(pred["BB"] == r["box"] and pred["HH"] == r["mask"], "endpoint replay")
    return pred


def level(hits):
    require(len(hits) % 4 == 0, "quartets")
    return {str(width): np.asarray(hits, dtype=bool).reshape(-1, width).all(axis=1)
            for width in (1, 2, 4)}


def changes(a, b):
    return [int((~a & b).sum()), int((a & ~b).sum())]


def summary(rows, ids, outputs):
    hits, counts = {}, {}
    for k in ("BB", "HB", "BH", "HH"):
        status = level([a == b for i in ids for a, b in zip(rows[i]["gold"], outputs[i][k], strict=True)])
        hits[k] = status
        counts[k] = dict(hits={n: int(v.sum()) for n, v in status.items()},
                         ties=sum(outputs[i][k].count(0) for i in ids))
        if k != "BB":
            counts[k]["from_BB"] = {n: changes(hits["BB"][n], s) for n, s in status.items()}
    return counts


def run(data, audit, tree, raw, reuse, out):
    import cv2
    from mq22_source import entries, check
    cv2.setNumThreads(1)
    rows, _ = load(data)
    seal = json.loads((audit/"seal.json").read_bytes())
    require(digest(audit/"summary.json") == SUMMARY and
            digest(audit/"matching.json") == seal["files"]["matching.json"], "design")
    pairs = json.loads((audit/"matching.json").read_bytes())["strict"]["clips"]
    ids = flatten(pairs)
    lookup = {(rows[i]["video"], rows[i]["image"]): i for i in ids}
    require(len(ids) == len(lookup) == 80, "matched frames")
    videos = Counter(v for v, _ in lookup)
    outputs = {}
    for path, meta in entries(tree, raw, reuse).values():
        if path.stem not in videos:
            continue
        blob = path.read_bytes()
        check(blob, meta)
        for frame in json.loads(blob)["video_annotations"]:
            i = lookup.pop((path.stem, frame["image"]["name"]), None)
            if i is not None:
                outputs[i] = decide(frame, rows[i])
    require(not lookup, "source support")
    stats = summary(rows, ids, outputs)
    out.mkdir()
    dump(out/"predictions.json", outputs)
    dump(out/"shapes.json", dict(main=SUMMARY, observations=stats))
    print((out/"shapes.json").resolve(), "pairs", len(pairs))
    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=6, type=Path)
    run(*cli.parse_args().paths)
