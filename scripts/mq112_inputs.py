"""Freeze equal-shape HICO controls for MQ112. No answers or old model votes.

python -B scripts/mq112_inputs.py MQ58 MQ87 MQ90 MQ106 MQ110 MQ111 OUT
"""
import argparse
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq58_capture import views
from mq77_inputs import MAP, load, seal
from mq77_policy import require
from mq84_views import requests
from mq87_views import assemble
from mq90_inputs import CPOSE
from mq106_read import grid_box
from mq111_geometry import pairs, protect, masks
from mq111_queue import rows, MASKS, INPUT

PAIRED = "a5bd9edfbb84215fc4dffc40737473879028957ca15e353ac380856e28064577"
PLAN = Path(__file__).resolve().parents[1]/"reports/mq112_repeat/protocol.md"
SEED = 20261228
ARMS = ("B", "C", "R1", "M1", "R2", "M2", "R3", "M3")


def draw(ids, sha, name):
    require(len(ids) >= 3, "insufficient translations")
    seed = int.from_bytes(sha256(f"{SEED}/{sha}/{name}".encode()).digest(), "big")
    return np.random.Generator(np.random.PCG64(seed)).choice(ids, 3, replace=False)


def controls(t, c, avoid, r):
    import cv2
    y, x = np.nonzero(t)
    a, b = x.min(), y.min()
    tile = t[b:y.max()+1, a:x.max()+1].astype(np.uint8)
    corr = cv2.matchTemplate(avoid.astype(np.uint8), tile, cv2.TM_CCORR)
    j, i = np.nonzero(corr < .5)
    dx, dy = i-a, j-b
    cx, cy = x.mean(), y.mean()
    pts = r["points"]
    span = math.dist(*pts)
    old = np.array([math.hypot(cx-u, cy-v) for u, v in pts])
    dist = np.array([np.hypot(cx+dx-u, cy+dy-v) for u, v in pts])
    legal = dist.argmin(0) == old.argmin()
    require(int(legal.sum()) == r["matches"], "population")
    k, = np.flatnonzero(legal & (dx == r["dx"]) & (dy == r["dy"]))
    l, u, right, bottom = r["person"]
    inside = (l <= cx+dx) & (cx+dx < right) & (u <= cy+dy) & (cy+dy < bottom)
    shift = np.hypot(dx, dy)/span
    drift = abs(dist-old[:, None]).max(0)/span
    legal[k] = False
    match = legal & (inside == inside[k]) & (abs(shift-shift[k]) <= .1)
    indices = {"C": k}
    for name, mask in (("R", legal), ("M", match)):
        for n, item in enumerate(draw(np.flatnonzero(mask), r["sha"], name), 1):
            indices[name+str(n)] = item
    output = {}
    for name, z in indices.items():
        xx, yy = x+dx[z], y+dy[z]
        require(not avoid[yy, xx].any(), "translation collision")
        if name == "C":
            require(c[yy, xx].all() and c.sum() == len(x), "C changed")
        output[name] = dict(dx=int(dx[z]), dy=int(dy[z]), shift=float(shift[z]),
                            drift=float(drift[z]), inside=bool(inside[z]),
                            overlap=float(c[yy, xx].mean()))
    return dict(options=int(legal.sum()), matched=int(match.sum()), moves=output)


def geometry(prev, old, frozen, prior):
    info = seal(prior/"paired", PAIRED)
    seg = dict(masks(old/"hico", old/"hico_raw", INPUT, MASKS))
    seg.update(masks(prior/"new", prior/"new_raw", info["prompts"], info["masks"][1]))
    seal(frozen/"hands_raw", info["hands"])
    detector = {d["sha"]: d["boxes"] for d in read(frozen/"hands_raw/raw.jsonl")}
    targets = {i: (p["box"], c["regions"]["pose"]) for i, _, c, p, _ in rows(prev, old, frozen)}
    paired = {}
    for r, (t, c) in pairs(prior/"paired", PAIRED):
        i = r["i"]
        if 112 <= i < 354:
            continue
        rect, pose = targets[i]
        shade = seg[r["sha"], tuple(rect)]
        region = grid_box(r["size"], rect).astype(bool)
        _, guard = protect(r["size"], r["person"], r["points"], pose+detector[r["sha"]])
        require(np.array_equal(t, region & shade & ~guard), "target mismatch")
        paired[i] = (r, controls(t, c, guard | region | shade, r), t)
    require(len(paired) == 87, "eligible rows")
    return paired


def originals(first, last):
    jobs = views(first/"geometry/jobs.json")
    links = load(first/"geometry/map.json", MAP[0])
    for i, row in enumerate(links):
        ref = row["refs"]["R"]
        if ref is not None:
            j, left = ref
            require(i == jobs[j]["i"] == row["i"], "source row")
            yield i, dict(im=jobs[j], panel="source", h=1-2*left)
    for i, r in enumerate(assemble(last/"pose", CPOSE)):
        if r["state"] == 3:
            yield i+354, dict(im=r["action"], panel="crossed", h=r["h"])


def prepare(first, last, prev, old, frozen, prior, out):
    import cv2
    cv2.setNumThreads(1)
    selected = geometry(prev, old, frozen, prior)
    index = []
    out.mkdir()
    with (out/"targets.bin").open("xb") as f:
        for i, v in originals(first, last):
            im = v["im"]
            require(im["points"][0][0] < im["points"][1][0] and v["h"] in (-1, 1), "pose")
            row = dict(i=i, **v, stamps=requests(v)[1]["N"])
            if i in selected:
                r, fields, t = selected.pop(i)
                require(v["h"] == r["h"] and all(im[k] == r[k] for k in
                        ("points", "size", "person", "sha", "name")), "HICO alignment")
                row.update(fields, area=int(t.sum()))
                f.write(np.packbits(t).tobytes())
            index.append(row)
    require(not selected and len({v["im"]["sha"] for v in index}) == 140, "coverage")
    count = {}
    for name, total, n in (("source", 84, 49), ("crossed", 56, 38)):
        part = [r for r in index if r["panel"] == name]
        active = [r for r in part if "moves" in r]
        require(len(part) == total and len(active) == n, "panel coverage")
        count[name] = dict(dual=total, active=n, nouns=len({r["im"]["name"] for r in active}),
                           min_uniform=min(r["options"] for r in active),
                           min_matched=min(r["matched"] for r in active))
    dump(out/"views.json", index)
    dump(out/"seal.json", dict(paired=PAIRED, seed=SEED, protocol=digest(PLAN),
         code=digest(Path(__file__)), coverage=count,
         files={p.name: digest(p) for p in out.iterdir()}))
    print(count, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=7, type=Path)
    prepare(*cli.parse_args().paths)
