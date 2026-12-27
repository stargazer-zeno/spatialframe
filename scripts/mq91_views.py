"""Construct a fixed set of MQ91 visual treatments for mq91_capture and replay.

Input is one training prompt plus frozen anonymous locations and pose order.
The model gets the rendered RGB and text only. Output order is a public convention.
"""
from hashlib import sha256
import math

from mq34_views import specifications, render
from mq55_geometry import translate
from mq77_policy import require

SHIFTS = ("Q", "W", "Qm", "Wm")


def active(r):
    return bool(r["xy"] and r["dy"] and r["donor"] is not None)


def texts(text, part, h, sha, swap):
    require(h in (-1, 1) and swap in (0, 1) and part in ("hand", "leg", "foot"), "mapping")
    neutral = sha256(("MQ84"+sha).encode()).digest()[-1] % 2
    q, suffix = text.rsplit("\nIdentify the ", 1)
    require(suffix.startswith(part+" by the color"), "response suffix")

    def named(first, names):
        i = first ^ swap
        line = f"Red marks the person's {names[i]} {part}. Blue marks the person's {names[1-i]} {part}."
        return q+"\n"+line+"\nIdentify the "+suffix
    return dict(L=text, E=named(int(h == -1), ("left", "right")),
                N=named(neutral, ("alpha", "beta")))


def specifications_for(r):
    """Return (condition, view number, rendering spec) in deterministic order."""
    base, _ = specifications(r, r["part"], {"pair": r["xy"]})
    items = [("D", 0, spec) for spec in base[:2]]
    if not r["xy"]:
        return items
    require(bool(r["h"]) and len(base) == 4, "pose")
    for shift in (SHIFTS if active(r) else ("Q",)):
        q = r["wrong"] if shift.startswith("W") else r["question"]
        pts = translate(r["xy"], r["dy"]) if shift.endswith("m") else r["xy"]
        choices, _ = specifications(dict(question=q, options=r["options"]), r["part"], {"pair": pts})
        for key in ("LEN" if shift == "Q" else "LE"):
            for code, text, points, swap in choices[2:]:
                prompt = texts(text, r["part"], r["h"], r["photo"]["sha"], swap)[key]
                items.append((key+shift, 1+swap+2*int(shift.endswith("m")), (code, prompt, points, swap)))
    return items


def layout(size):
    """Model card dynamic aspect-ratio rule for 1..12 tiles, excluding thumbnail."""
    w, h = size
    require(0 < w and 0 < h, "size")
    shapes = {(a, b) for n in range(1, 13) for a in range(1, n+1) for b in range(1, n+1) if a*b <= 12}
    best, diff = None, math.inf
    for x, y in sorted(shapes, key=math.prod):
        gap = abs(w/h-x/y)
        if gap < diff or (gap == diff and w*h > .5*448**2*x*y):
            best, diff = (x, y), gap
    return best


def tiles(im):
    cols, rows = layout(im.size)
    resized = im.resize((448*cols, 448*rows))
    views = [resized.crop((448*x, 448*y, 448*(x+1), 448*(y+1)))
             for y in range(rows) for x in range(cols)]
    if len(views) > 1:
        views.append(im.resize((448, 448)))
    return views


def pictures(im, specs):
    images, seen = {}, {}
    for _, j, spec in specs:
        signature = spec[2], spec[3]
        require(seen.setdefault(j, signature) == signature, "different views share cache key")
        if j not in images:
            images[j] = render(im, spec)
    require(list(images) == list(range(len(images))), "view order")
    return list(images.values())


def sample(rows):
    """Cover each part, no-pair fallback and largest tiling, chosen without outcomes."""
    chosen = []
    for part in ("hand", "foot", "leg"):
        ids = [i for i, r in enumerate(rows) if active(r) and r["part"] == part]
        require(ids, "missing part")
        pilot = [i for i in ids if rows[i]["pilot"]]
        chosen.extend((pilot or ids)[:2])
    chosen.append(next(i for i, r in enumerate(rows) if not r["xy"]))
    chosen.append(max((i for i, r in enumerate(rows) if active(r)),
                      key=lambda i: math.prod(layout(rows[i]["photo"]["size"]))))
    return list(dict.fromkeys(chosen))
