"""Measure anonymous candidate separation and pool row-major image features.

python -B scripts/mq51_pool.py GRID_DIR NEW_DIR
Write private interpolation maps and a shareable aggregate summary.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq51_grid import BUDGET, METER, PINS

OFFSETS = np.array(list(product([0, -.25, .25], repeat=2)))
PARTS = ("hand", "foot", "leg")


def bilinear(uv, grid):
    """Coordinates in cell widths/heights from the top left, clamp to edge centers."""
    h, w = grid
    a = np.asarray(uv, dtype=float)
    require(h > 0 and w > 0 and a.ndim == 2 and a.shape[1] == 2 and np.isfinite(a).all(),
            "invalid grid or points")
    x, y = np.clip(a-.5, 0, [w-1, h-1]).T
    col, row = np.arange(w), np.arange(h)
    wx = np.maximum(0, 1-np.abs(x[:, None]-col))
    wy = np.maximum(0, 1-np.abs(y[:, None]-row))
    weights = (wy[:, :, None]*wx[:, None, :]).reshape(len(a), h*w)
    require(np.allclose(weights.sum(1), 1, rtol=0, atol=1e-12), "pool normalization")
    return weights


def pool(features, uv, grid):
    """Shared scorer inputs for the two slots. Features exclude image delimiters."""
    h, w = grid
    require(features.ndim == 2 and features.shape[0] == h*w and np.isfinite(features).all()
            and np.shape(uv) == (2, 2), "bad features")
    return bilinear(uv, grid) @ features


def cell(uv, grid):
    h, w = grid
    return np.clip(np.floor(uv), 0, [w-1, h-1]).astype(int)


def tv(a, b):
    return .5*np.abs(a-b).sum(-1)


def measure(xy, size, grid):
    h, w = grid
    a = np.asarray(xy, dtype=float)
    require(a.shape == (2, 2) and np.shape(size) == (2,) and (a >= 0).all() and
            (a < size).all() and (np.asarray(size) > 0).all(), "out of bounds")
    scale = np.array([w, h])/size
    uv = a*scale
    cells = cell(uv, grid)
    same = bool((cells[0] == cells[1]).all())
    edge = bool(((uv < .5) | (uv > [w-.5, h-.5])).any())
    yy, xx = np.indices(grid)
    masks = np.array([((abs(xx-x) <= 1) & (abs(yy-y) <= 1)).ravel() for x, y in cells])
    box = masks/masks.sum(1, keepdims=True)
    p, q = [bilinear(pt+OFFSETS, grid) for pt in uv]
    d = tv(p[:, None], q[None, :])
    shift = (a+.5)*scale
    shifted = cell(shift, grid)
    weights = np.stack([p[0], q[0]])
    maps = [{str(j): float(row[j]) for j in np.flatnonzero(row)} for row in weights]
    return dict(same=same, edge=edge, uv=uv.tolist(), weights=maps,
                tv=float(d[0, 0]), worst=float(d.min()), box=float(tv(*box)),
                shift_same=bool((shifted[0] == shifted[1]).all()),
                shift_tv=float(tv(*bilinear(shift, grid))))


def summary(records):
    """Counts are over available positions only. Preserve all rows in denominators."""
    usable = [r for r in records if r["m"] is not None]
    vals = [r["m"] for r in usable]
    require(len(vals) > 0, "no candidates")
    def count(condition):
        return int(sum(condition(r) for r in vals))
    result = dict(n=len(records), available=len(vals), missing=len(records)-len(vals),
                  tokens=sum(r["tokens"] for r in records),
                  available_tokens=sum(r["tokens"] for r in usable),
                  same=count(lambda r: r["same"]), edge=count(lambda r: r["edge"]),
                  edge_pass=count(lambda r: r["edge"] and r["tv"] >= .5),
                  distinct_fail=count(lambda r: not r["same"] and r["tv"] < .5),
                  same_pass=count(lambda r: r["same"] and r["tv"] >= .5),
                  shifted_cell_change=count(lambda r: r["same"] != r["shift_same"]),
                  shifted_pass_change=count(lambda r: (r["tv"] >= .5) != (r["shift_tv"] >= .5)))
    for k in ("tv", "box", "worst"):
        result[k] = dict(pass_count=count(lambda r: r[k] >= .5),
                         disjoint=count(lambda r: r[k] >= 1-1e-12),
                         median=float(np.median([r[k] for r in vals])))
    return result


def run(folder, out):
    seal = load(folder/"seal.json")
    require(seal["capture"] == PINS and seal["meter"] == METER and
            seal["processors"] == ["q4", "q8"] and
            seal["source"] == digest(Path(__file__).with_name("mq51_grid.py")) and
            set(seal["files"]) == {"grid.json"}, "grid provenance")
    verify(folder, seal["files"])
    rows = load(folder/"grid.json")
    require(Counter(r["part"] for r in rows) == dict(hand=240, foot=245, leg=124)
            and len({r["i"] for r in rows}) == 609 and sum(bool(r["xy"]) for r in rows) == 435,
            "bad cohort")
    out.mkdir()
    result = {}
    for key in BUDGET:
        records = []
        for r in rows:
            grid = r["grids"][key]
            m = measure(r["xy"], r["size"], grid) if r["xy"] else None
            records.append(dict(i=r["i"], part=r["part"], grid=grid, tokens=grid[0]*grid[1], m=m))
        result[key] = {part: summary([r for r in records if part in ("all", r["part"])])
                       for part in (*PARTS, "all")}
        dump(out/(key+".json"), records)
        print(key, [(k, v["same"], v["tv"]["pass_count"], v["available"])
                    for k, v in result[key].items()])
    passed = all(5*result["default"][k]["tv"]["pass_count"] >=
                 4*result["default"][k]["available"] for k in PARTS)
    dump(out/"summary.json", dict(budgets=BUDGET, counts=result, geometric_gate=passed,
                                  model_forward=False, reads_gold=False))
    dump(out/"seal.json", dict(grid=digest(folder/"seal.json"), code=digest(Path(__file__)),
         files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
