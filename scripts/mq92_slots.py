"""Blind MQ92 region assignment for capture, scoring and geometry checks.

Map two points to row-major dynamic InternVL tiles. Bind patches to named
color slots while holding the full scene, question and pose order fixed.
"""
import math

from mq55_geometry import translate
from mq77_policy import require
from mq91_views import active, layout, specifications_for, sample as pilot91

PRIMARY = "CXMRG"
MISMATCH = "WJK"


def windows(points, size):
    cols, rows = layout(size)
    width, height = size
    require(len(points) == 2 and points[0][0] < points[1][0], "screen order")
    result = []
    for x, y in points:
        require(0 <= x < width and 0 <= y < height, "point outside")
        u, v = [min(16*n-2, max(1, math.floor((p+.5)*16*n/d)))
                for p, n, d in [(x, cols, width), (y, rows, height)]]
        result.append([((b//16)*cols+a//16)*256+(b % 16)*16+a % 16
                       for b in range(v-1, v+2) for a in range(u-1, u+2)])
    return result


def grids(r):
    size = r["photo"]["size"]
    w = windows(r["xy"], size)
    t = windows(translate(r["xy"], r["dy"]), size) if active(r) else []
    return w, t


def geometry(w, t):
    return dict(overlap=len(set(w[0]) & set(w[1])),
                cross=any(len({k//256 for k in block}) > 1 for block in w),
                moved_overlap=len(set(sum(w, [])) & set(sum(t, []))) if t else None,
                moved_self=any(set(a) & set(b) for a, b in zip(w, t)) if t else None)


def candidates(rows):
    return [j for j, r in enumerate(rows) if r["xy"]]


def sample(rows):
    picked = [j for j in pilot91(rows) if rows[j]["xy"]]
    for k in ("cross", "overlap"):
        picked.append(next(j for j in candidates(rows) if geometry(*grids(rows[j]))[k]))
    picked.append(next(j for j in candidates(rows) if not active(rows[j])))
    return list(dict.fromkeys(picked))


def specs(r):
    require(bool(r["xy"]), "no pair")
    prompts = {(k, sp[3]): sp[1] for k, _, sp in specifications_for(r) if k in ("EQ", "EW")}
    arms = PRIMARY+("T"+MISMATCH if active(r) else "")
    return [(k, swap, prompts["EW" if k in MISMATCH else "EQ", swap])
            for k in arms for swap in (0, 1)]


def assign(k, swap, w, t):
    """Return full-scene index, local-view index and color-ordered patch indices."""
    require(k in set(PRIMARY+"T"+MISMATCH) and swap in (0, 1), "arm")
    full = 1+swap+(3 if k == "G" else 0)
    local = full if k == "R" else (3 if k == "G" else 0)
    blocks = t if k in "TK" else w
    require(len(blocks) == 2, "shift undefined")
    red = swap ^ int(k in "XJ")
    return full, local, [blocks[red], blocks[1-red]]


def pictures(im, r):
    from mq8_vlm import tag
    from PIL import Image
    require(list(im.size) == r["photo"]["size"], "size")
    gray = Image.new("RGB", im.size, (128,)*3)
    return [view for src in (im, gray) for view in (src, tag(src, r["xy"], 0), tag(src, r["xy"], 1))]
