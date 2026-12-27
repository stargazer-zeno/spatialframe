"""Inspect projected grid cells and fixed fallbacks, without fitting or scoring.

python -B scripts/mq91_cells.py INPUTS DECODE PIN OUT_JSON
Consumes frozen points and decision availability. No raw photos or answer labels.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from PIL import Image

from mq8_data import digest, dump
from mq8_vlm import tag
from mq77_inputs import seal, load
from mq77_policy import require
from mq91_capture import design, INPUTS
from mq91_views import layout, active

SPEC = Path(__file__).resolve().parents[1]/"reports/mq91_internvl/feasibility.md"
CHECK = "16556a08656668ef2597a5757d6539c3fc875344290d0ae5d639886f12e3cc12"


def indices(x, size, n):
    return np.minimum(n-1, np.floor((np.asarray(x)+.5)*n/size).astype(int))


def grid(size, points, shape, ink):
    w, h = size
    u, v = (16*d for d in shape)
    x, y = ink
    occupied = set(zip(indices(x, w, u), indices(y, h, v)))
    cells = [(int(indices(a, w, u)), int(indices(b, h, v))) for a, b in points]
    clean = [c not in occupied for c in cells]
    radius = min(.4*math.dist(*points), max(5, .04*min(size)))
    usable = []
    for a, b in points:
        usable.append(any((i, j) not in occupied and
                          math.hypot((i+.5)*w/u-.5-a, (j+.5)*h/v-.5-b) < radius
                          for j in range(v) for i in range(u)))
    return dict(distinct=cells[0] != cells[1], clean_points=sum(clean),
                clean_pair=all(clean) and cells[0] != cells[1], inside_pair=all(usable))


def inspect(size, points):
    im = Image.new("RGB", tuple(size))
    masks = [np.asarray(tag(im, points, j)).any(axis=2) for j in (0, 1)]
    require(np.array_equal(*masks), "asymmetric ring pixels")
    y, x = np.nonzero(masks[0] | masks[1])
    shape = layout(size)
    first = grid(size, points, shape, (x, y))
    single = shape == (1, 1)
    thumb = first if single else grid(size, points, (1, 1), (x, y))
    return dict(single=single, distinct=first["distinct"], clean_points=first["clean_points"],
                clean_pair=first["clean_pair"], inside_pair=first["inside_pair"],
                both_clean=first["clean_pair"] and thumb["clean_pair"],
                both_inside=first["inside_pair"] and thumb["inside_pair"])


def run(inputs, decoded, pin, out):
    require(digest(SPEC) == CHECK and seal(decoded, pin)["inputs"] == INPUTS, "diagnostic inputs")
    rows = design(inputs)
    records = load(decoded/"decisions.json")
    groups = {}
    for r, d in zip(rows, records, strict=True):
        require(r["i"] == d["i"], "same prompt")
        metrics = dict(n=1, direct_tie=int(not d["pred"]["D"]))
        keys = ["all"]
        if r["xy"]:
            metrics |= inspect(r["photo"]["size"], r["xy"])
            keys += ["pair", r["part"]]
            if active(r):
                metrics.update(up=r["dy"] < 0, down=r["dy"] > 0)
                keys += ["main", "main_"+r["part"]]
        else:
            keys.append("fallback")
        for key in keys:
            groups.setdefault(key, Counter()).update(metrics)
    require(groups["main"]["up"]+groups["main"]["down"] == 399 and groups["pair"]["n"] == 435
            and groups["fallback"]["n"] == 174, "coverage")
    dump(out, dict(plan=CHECK, input=INPUTS, decoded=pin, groups=groups))
    for k in ("pair", "fallback", "main", "main_hand", "main_foot", "main_leg"):
        print(k, dict(groups[k]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "inputs decoded pin out".split():
        ap.add_argument(field, type=str if field == "pin" else Path)
    run(*vars(ap.parse_args()).values())
