"""Single-query contact rule with deferral, plus the MQ75 box stress test.

Import decide(lower, upper, center) for two-candidate routing. Run
python -B scripts/mq75_contact.py MQ22_TRAIN TREE RAW REUSE FEATURES NEW_DIR
to verify polygon features and build private bounding-rectangle evidence.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq75_data import SOURCE, raster, read, require

TOL = 1e-10


def decide(lower, upper, center):
    """Return forced choice and certified choice as signs. Zero means defer.

    Each input ends in a length-two candidate axis. Center scores increase
    with proximity. The certificate concerns only the supplied intervals.
    """
    lo, hi, c = map(np.asarray, (lower, upper, center))
    require(lo.shape == hi.shape == c.shape and lo.ndim >= 1 and lo.shape[-1] == 2,
            "expected two hands")
    require(np.isfinite(c).all() and np.all((0 <= lo) & (lo <= hi + 1e-15) & (hi <= 1)),
            "invalid bounds")
    gap = lo[..., 1] - lo[..., 0]
    fallback = c[..., 1] - c[..., 0]
    g = np.where(abs(gap) <= TOL, fallback, gap)
    forced = np.where(abs(g) <= TOL, 0, np.sign(g))
    safe = (lo[..., 1] - hi[..., 0] > TOL).astype(int) - (lo[..., 0] - hi[..., 1] > TOL)
    return forced, safe


def rectangle(e):
    from mq8_contacts import box
    x, y, a, b = box(e)
    return raster({"segments": [[[x, y], [x, b], [a, b], [a, y]]]})


def prepare(source, tree, raw, reuse, features, out):
    import cv2
    from mq8_contacts import box
    from mq8_visor import center
    from mq22_contact import verify
    from mq22_source import check, entries
    cv2.setNumThreads(1)
    require(digest(source / "seal.json") == SOURCE, "training source")
    x, y, _, _ = read(features)
    rows = [r for r in verify(source)[0] if r.get("targets")]
    key = {(r["video"], r["image"]): i for i, r in enumerate(rows)}
    out.mkdir()
    counts = np.zeros_like(x[..., :2])
    order = np.array([r["order"] for r in rows])
    for file_no, (p, meta) in enumerate(entries(tree, raw, reuse).values(), 1):
        blob = p.read_bytes()
        check(blob, meta)
        for f in json.loads(blob)["video_annotations"]:
            i = key.pop((p.stem, f["image"]["name"]), None)
            if i is None:
                continue
            r = rows[i]
            by_name = {}
            for item in f["annotations"]:
                by_name.setdefault(item["name"].strip().casefold(), []).append(item)
            hands = [by_name[s + " hand"][0] for s in ("left", "right")]
            hands.sort(key=lambda h: center(box(h)))
            require([center(box(h)) for h in hands] == r["hands"], "candidate centers")
            raw_h = [raster(h).astype(bool) for h in hands]
            rect_h = [rectangle(h).astype(bool) for h in hands]
            for t, ref in enumerate(r["targets"]):
                obj, = by_name[ref["name"]]
                touch = [j for j, h in enumerate(hands) if obj["id"] == h["in_contact_object"]]
                require(touch == [int(y[i, t] > 0)], "independent link")
                for shape, masks in ((raster, raw_h), (rectangle, rect_h)):
                    dist = cv2.distanceTransform(1 - shape(obj), cv2.DIST_L2, 3)
                    for j, mask in enumerate(masks):
                        values = dist[mask]
                        require(len(values), "empty hand")
                        pair = [np.count_nonzero(values <= radius) / len(values) for radius in (3, 10)]
                        if shape is rectangle:
                            counts[i, t, j] = pair
                        else:
                            center_score = -math.dist(center(box(obj)), center(box(hands[j]))) / 1920
                            a = x[i, t, j]
                            require(max(abs(a[0] - center_score), abs(a[3] - pair[0]),
                                        abs(a[4] ** 2 - pair[1])) < 1e-12, "polygon replay")
        if file_no % 20 == 0:
            print(file_no, "files checked", flush=True)
    require(not key, "frame coverage")
    np.savez(out / "boxes.npz", bounds=counts, order=order)
    dump(out / "seal.json", dict(code=digest(Path(__file__)), source=digest(features / "seal.json"),
                                 output=digest(out / "boxes.npz"), checked=int(abs(y).sum())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "tree", "raw", "reuse", "features", "out"):
        parser.add_argument(k, type=Path)
    prepare(**vars(parser.parse_args()))
