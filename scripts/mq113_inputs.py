"""Prepare training-only geometry without answers. Run from the project root.

python -B scripts/mq113_inputs.py MQ33 MQ91 NEW
"""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from mq8_data import digest, dump, read
from mq8_vlm import tag, COLORS
from mq31_chains import extract, locate, endpoints, prompt
from mq33_inputs import image
from mq77_inputs import load, seal
from mq77_policy import require
from mq105_prepare import SOURCES
from mq111_capture import stamp

PLAN = Path(__file__).resolve().parents[1]/"reports/mq113_limbs/protocol.md"
ARMS = "FEO"


def circle(size, xy):
    r = min(.40*math.dist(*xy), max(5, .04*min(size)))
    frame = Image.new("L", size)
    draw = ImageDraw.Draw(frame)
    for i, (x, y) in enumerate(xy):
        box = (x-r, y-r, x+r, y+r)
        draw.ellipse(box, outline=2*i+2, width=max(2, int(.36*r)))
        draw.ellipse(box, outline=2*i+1, width=max(1, int(.28*r)))
    return np.asarray(frame), r


def ellipse(shape, segments, r, budget, rotate):
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    residual = []
    clipped = False
    for a, b in segments:
        x, y = (np.array(a)+b)/2
        u, v = (np.array(b)-a)/2
        if rotate:
            u, v = -v, u
        rx, ry = math.hypot(u, r), math.hypot(v, r)
        clipped |= bool(x < rx or y < ry or x+rx > w or y+ry > h)
        dx, dy = xx+.5-x, yy+.5-y
        residual.append(((np.hypot(dx-u, dy-v)+np.hypot(dx+u, dy+v))/2
                         - math.hypot(u, v, r)).ravel())
    owner = np.argmin(np.abs(residual), axis=0)
    out = np.zeros(h*w, np.uint8)
    for j, d in enumerate(residual):
        color, white = budget[2*j:2*j+2]
        ix = np.flatnonzero(owner == j)
        require(len(ix) >= color+white > 0, "insufficient visible pixels")
        # Stable cutoff, including the last equal-distance tie in raster order.
        err = np.abs(d[ix])
        threshold = np.partition(err, color+white-1)[color+white-1]
        ix = ix[err <= threshold]
        take = ix[np.argsort(np.abs(d[ix]), kind="stable")[:color+white]]
        out[take] = 2*j+2
        out[take[np.argsort(-d[take], kind="stable")[:color]]] = 2*j+1
    return out.reshape(shape), clipped


def paint(im, mask, swap):
    v = np.array(im)
    v[(mask == 2) | (mask == 4)] = 255
    for j in range(2):
        v[mask == 2*j+1] = ImageColor.getrgb(COLORS[j ^ swap])
    return Image.fromarray(v)


def render(row):
    im = image(row["photo"])
    xy, segments = row["xy"], row["segments"]
    np.testing.assert_array_equal(np.mean(segments, axis=1), xy)
    base, r = circle(im.size, xy)
    budget = np.bincount(base.ravel(), minlength=5)[1:]
    text = prompt(row["question"], row["part"])
    views = {}
    flags = dict(long=any(math.dist(a, b) > 2*r for a, b in segments))
    for k in ARMS:
        mask = base
        if k != "F":
            mask, flags["clip"+k] = ellipse(base.shape, segments, r, budget, k == "O")
        np.testing.assert_array_equal(np.bincount(mask.ravel(), minlength=5)[1:], budget)
        views[k] = [(paint(im, mask, s), text) for s in (0, 1)]
    for s in (0, 1):
        np.testing.assert_array_equal(views["F"][s][0], tag(im, xy, s))
    return views, dict(**flags, budget=budget.tolist())


def prepare(lower, base, out):
    seal(lower/"data", SOURCES["lower"])
    seal(base/"inputs", SOURCES["index"])
    by = {r["photo"]["sha"]: r for r in load(base/"inputs/rows.json")
          if r["part"] in ("foot", "leg")}
    require(len(by) == 369, "roster")
    rows = []
    files = [read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics", "anonymous")]
    for raw, diag, views in zip(*files, strict=True):
        r = by.pop(raw["sha"])
        size = r["photo"]["size"]
        require(diag["selection"]["frame"]["index"] == 0 and not diag["subject_verified"]
                and raw["boxes"][0] == [0, 0, *size], "frame")
        body = extract(raw["joints"][0], size, "coco133")
        xy, info = locate([body], size, r["part"], "middle", resolved=True)
        for old in (r["xy"], views["frame"]["middle"]):
            np.testing.assert_array_equal(xy, old)
        row = {k: r[k] for k in ("i", "part", "group", "h")}
        if xy:
            j = info["left_index"]
            require(r["h"] == 1-2*j, "sign")
            start, end = endpoints(body, r["part"])
            row.update(xy=xy, photo=r["photo"], question=r["question"],
                       segments=[[start[t], end[t]] for t in (j, 1-j)],
                       ambiguous=info["margin"] <= 0, reverse=info["order"] == "reverse",
                       multi=diag["people"] > 1)
            images, meta = render(row)
            row.update(meta, stamps={k: stamp(v) for k, v in images.items()})
        else:
            require(r["h"] == 0, "fallback")
        rows.append(row)
    require(not by and len({r["i"] for r in rows}) == 369, "missing row")
    summary = {}
    for part, n, live in [("foot", 245, 168), ("leg", 124, 83)]:
        subset = [r for r in rows if r["part"] == part]
        valid = [r for r in subset if r["h"]]
        require((len(subset), len(valid)) == (n, live), "coverage")
        summary[part] = dict(n=n, marked=live, pixels=sum(sum(r["budget"]) for r in valid),
                             **{k: sum(r[k] for r in valid)
                                for k in ("long", "ambiguous", "reverse", "multi", "clipE", "clipO")})
    out.mkdir()
    dump(out/"views.json", rows)
    dump(out/"geometry.json", summary)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PLAN),
         files={p.name: digest(p) for p in out.iterdir()}))
    print(summary, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("lower", "base", "out"):
        cli.add_argument(name, type=Path)
    prepare(*vars(cli.parse_args()).values())
