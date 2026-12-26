"""Post hoc duplicate audit for MQ39 Halpe controls.

Usage: python -B scripts/mq39_audit.py HALPE_JSON CHECK_DIR NEW_JSON
Recount by box overlap and exact shared keypoints, without tuning the link.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import iou, PINS, training
from mq33_inputs import ensure
from mq39_track import link


def inspect(path, run):
    ensure(digest(path) == PINS["halpe_train_v1.json"], "version")
    ref = json.loads((run/"summary.json").read_bytes())["halpe"]["comparison"]["all"]
    data = json.loads(path.read_bytes())
    photos = {im["id"]: im for im in data["images"]}
    groups = defaultdict(list)
    for row in data["annotations"]:
        im = photos[row["image_id"]]
        x, y, w, h = row["bbox"]
        k = row["keypoints"]
        p = [(k[i], k[i+1], float(k[i+2] == 2)) for i in range(0, 39, 3)]
        groups[training(im["file_name"])].append(((x, y, x+w, y+h), p, im))
    counts = defaultdict(Counter)
    for poses in groups.values():
        for (a, u, im), (b, v, _) in combinations(poses, 2):
            overlap = iou(a, b)
            band = next(name for cut, name in ((.3, "below30"), (.7, "30to70"),
                                               (.9, "70to90"), (1.01, "90plus")) if overlap < cut)
            c = counts[band]
            c["pairs"] += 1
            check = link(u, v, (im["width"], im["height"]))
            if check["status"] == "clear":
                c["clear"] += 1
                c["equal_box"] += int(a == b)
                c["equal_pose13"] += int(u == v)
                c["zero_median"] += int(check["median"] == 0)
    for key in ("clear", "pairs"):
        ensure(sum(row[key] for row in counts.values()) == ref[key], "recount")
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("path", "run", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    result = inspect(args.path, args.run)
    dump(args.out, result)
    print(result)
