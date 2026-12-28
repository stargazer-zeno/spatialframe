"""Turn frozen training masks into matched B, R, V, S decisions without answer keys.

python -B scripts/mq106_read.py INPUTS CAPTURE INPUT_PIN RAW_PIN NEW
Store masks privately. Only scoring aggregates may be copied into the report.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq75_contact import rectangle
from mq77_inputs import load, seal
from mq77_policy import require
from mq88_data import sign
import mq89_geometry as geo
from mq90_rules import vote
import mq106_capture as capture
from mq106_inputs import stamp

ARMS = "BRVS"


def human_box(rect):
    x, y, a, b = rect
    return rectangle({"segments": [[[x, y], [x, b], [a, b], [a, y]]]})


def contact(rect, hands, mask):
    """All arms get the same hand boxes. Empty masks revert to the supplied box."""
    centers = [((x+a)/2, (y+b)/2) for x, y, a, b in [rect, *hands]]
    fallback = sign((math.dist(centers[0], centers[1])-math.dist(centers[0], centers[2]))/1920)
    base = human_box(rect)
    if mask.any():
        _, (tight, _, hull) = geo.simple(mask)
        shapes = [base, tight, hull, mask]
    else:
        shapes = [base]*4
    stats = geo.measure(list(map(human_box, hands)), shapes, geo.dilation())
    scores = {k: geo.decision(stats["den"], value, fallback) for k, value in zip(ARMS, stats["values"])}
    return dict(stats, fallback=fallback, votes=scores)


def grid_box(size, box):
    """Pixel centers in the detector's half-open rectangle, with no image rescaling."""
    w, h = size
    x, y, a, b = box
    xs, ys = np.arange(w)+.5, np.arange(h)+.5
    return (((xs >= x) & (xs < a))[None, :] & ((ys >= y) & (ys < b))[:, None]).astype(np.uint8)


def regions(size, box, s):
    import cv2
    b = grid_box(size, box)
    require(b.shape == s.shape, "wrong mask axes")
    r, v = np.zeros_like(s), np.zeros_like(s)
    if s.any():
        x, y, w, h = cv2.boundingRect(s)
        r[y:y+h, x:x+w] = 1
        count, labels, stats, _ = cv2.connectedComponentsWithStats(s, connectivity=8)
        for p in range(1, count):
            x, y, w, h = stats[p, :4]
            local = (labels[y:y+h, x:x+w] == p).astype(np.uint8)
            hull = cv2.convexHull(cv2.findNonZero(local))
            cv2.fillConvexPoly(v[y:y+h, x:x+w], hull, 1)
        require((s <= v).all() and (v <= r).all(), "region containment")
    return dict(B=b, R=r, V=v, S=s)


def nearest(points, mask, fallback):
    """Compare closest valid point on each side, reverting to the frozen O vote on ties."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return fallback
    x, y = xs+.5, ys+.5
    distances = [min(float(((x-u)**2+(y-v)**2).min()) for u, v in side) for side in points]
    a, b = distances
    return fallback if a == b else (1 if b < a else -1)


def holding(rect, row, mask):
    fallback = vote(row["wrists"], rect)
    require(fallback == row["original"] != 0, "original detector vote")
    wrists = [[p] for p in row["wrists"]]
    shapes = regions(row["size"], rect, mask)
    votes = {"O": fallback}
    for key, points in (("", wrists), ("tip_", row["tips"] or wrists)):
        for k, s in shapes.items():
            votes[key+k] = nearest(points, s, fallback)
    return dict(votes=votes, tips=row["tips"] is not None,
                area={k: int(s.sum()) for k, s in shapes.items()})


def run(folder, raw, pin, raw_sha, out):
    import cv2
    cv2.setNumThreads(1)
    meta = seal(folder, pin)
    kind, prompts = capture.prompts(folder, pin)
    info = seal(raw, raw_sha)
    require(info["inputs"] == pin and info["code"] == digest(Path(capture.__file__))
            and info["model"] == capture.PINS and info["stats"]["images"] == len(prompts),
            "unverified producer")
    joins = load(folder/"join.json")
    records = load(raw/"records.json")
    masks = capture.unpack(raw/"masks.bin", records)
    result = []
    for req, join, item, mask in zip(prompts, joins, records, masks, strict=True):
        require(req["sha"] == item["sha"] and item["size"] == join["size"], "photo alignment")
        if kind == "visor":
            values = contact(req["box"], join["hands"], mask)
        else:
            values = holding(req["box"], join, mask)
        values.update(sha=item["sha"], i=join["i"], j=join.get("j"), empty=item["area"] == 0)
        result.append(values)
    out.mkdir()
    dump(out/"votes.json", result)
    dump(out/"seal.json", dict(kind=kind, **stamp(), reader=digest(Path(__file__)),
              inputs=pin, raw=raw_sha, coverage=meta["coverage"], stats=info["stats"],
              files={"votes.json": digest(out/"votes.json")}))
    print(kind, len(result), sum(v["empty"] for v in result), digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("raw", type=Path)
    cli.add_argument("pin")
    cli.add_argument("raw_sha")
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    run(a.inputs, a.raw, a.pin, a.raw_sha, a.out)
