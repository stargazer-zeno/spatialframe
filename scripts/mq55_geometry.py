"""Plan vertical control placements on MQ51 anonymous pairs, without labels.

python -B scripts/mq55_geometry.py GRID NEW
GRID is the sealed MQ51 capture directory. Only summary.json is public.
"""
import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path

from mq8_data import digest, dump
from mq8_vlm import tag
from mq16_fit import load, require
from mq23_transfer import verify
from mq51_audit import GRID

FRACTIONS = (.25, .30, .35, .40, .20, .15)


def translate(points, dy):
    return [[x, y+dy] for x, y in points]


def within(points, size, radius):
    return all(radius+1 <= p < dim-radius-1 for xy in points for p, dim in zip(xy, size))


def preserved(points, size, dy):
    """The drawn pixels, including the two white outlines, must translate exactly."""
    from PIL import Image, ImageChops
    canvas = Image.new("RGB", tuple(size))
    moved = translate(points, dy)
    orig = tag(canvas, points, 0)
    shifted = tag(canvas, moved, 0)
    first = orig.convert("L").point(lambda x: 255 if x else 0)
    second = shifted.convert("L").point(lambda x: 255 if x else 0)
    return (first.getbbox() is not None and not ImageChops.multiply(first, second).getbbox()
            and not ImageChops.difference(ImageChops.offset(orig, 0, dy), shifted).getbbox())


def choose(i, points, size):
    if not points:
        return "absent", 0
    d = math.dist(*points)
    require(points[0][0] < points[1][0] and d > 0, "position order")
    r = min(.40*d, max(5, .04*min(size)))
    if not within(points, size, r):
        return "edge", 0
    direction = 1 if sha256(f"MQ55:{i}".encode()).digest()[0] % 2 else -1
    failure = "no_space"
    for ratio in FRACTIONS:
        for dy in (direction*round(ratio*min(size)), -direction*round(ratio*min(size))):
            moved = translate(points, dy)
            if not within(moved, size, r):
                continue
            if min(math.dist(a, b) for a in points for b in moved) < 2*r+3:
                continue
            if preserved(points, size, dy):
                return "shift", dy
            failure = "raster"
    return failure, 0


def build(grid):
    require(digest(grid/"seal.json") == GRID, "grid seal")
    verify(grid, load(grid/"seal.json")["files"])
    rows = []
    for g in load(grid/"grid.json"):
        reason, dy = choose(g["i"], g["xy"], g["size"])
        rows.append(dict(i=g["i"], part=g["part"], pilot=g["pilot"], reason=reason, dy=dy,
                         ratio=abs(dy)/min(g["size"])))
    require(len({r["i"] for r in rows}) == len(rows) == 609, "cohort")
    return rows


def summary(rows):
    def describe(items):
        return dict(n=len(items), reasons=dict(Counter(r["reason"] for r in items)),
                    up=sum(r["dy"] < 0 for r in items), down=sum(r["dy"] > 0 for r in items),
                    nominal=sum(abs(r["ratio"]-.25) < .005 for r in items))
    return dict(all=describe(rows), pilot=describe([r for r in rows if r["pilot"]]),
                **{part: describe([r for r in rows if r["part"] == part])
                   for part in ("hand", "foot", "leg")})


def run(grid, out):
    rows = build(grid)
    details = summary(rows)
    out.mkdir()
    dump(out/"rows.json", rows)
    dump(out/"summary.json", details)
    dump(out/"seal.json", dict(source=digest(Path(__file__)), grid=GRID,
         files={name: digest(out/name) for name in ("rows.json", "summary.json")}))
    print(details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
