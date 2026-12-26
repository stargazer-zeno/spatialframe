"""Post-hoc error concentration in the four anatomy by screen-order cells.

Run python -B scripts/mq24_grid.py INPUT FIT NEW.json. No new model fits.
Rates give each supported noun and each of its four cells equal weight.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq22_contact import distinct
from mq24_score import read_case, validate, estimates

KEYS = ("center", "rect_center", "mean_hand", "W", "WA", "WF", "WAF")


def cell(r):
    return 2*r["side"]+r["target"]


def tabulate(rows, pred):
    keys = defaultdict(lambda: [[] for _ in range(4)])
    for i, r in enumerate(rows):
        keys[r["name"]][cell(r)].append(i)
    full = {name: v for name, v in sorted(keys.items())
            if distinct([{rows[i]["photo"] for i in g} for g in v])}
    hit = np.array([[int(p[k] == r["target"]) for k in KEYS] for r, p in zip(rows, pred)])
    cells = np.array([cell(r) for r in rows])
    overall = []
    for j in range(4):
        h = hit[cells == j]
        if not len(h):
            raise ValueError("no rows for one cell")
        gains = {}
        for base in ("center", "mean_hand"):
            d = h[:, -1]-h[:, KEYS.index(base)]
            gains[base] = dict(net=int(d.sum()), fixed=int((d > 0).sum()), broken=int((d < 0).sum()))
        overall.append(dict(n=len(h), hits=dict(zip(KEYS, h.sum(0).tolist())), versus=gains))
    if not full:
        return dict(cells=overall, names=0)
    rates = np.array([[hit[g].mean(0) for g in blocks] for blocks in full.values()])
    balanced = rates.mean(1)
    ave = dict(zip(KEYS, balanced.mean(0).tolist()))
    versus = {}
    for col, base in enumerate(KEYS[:-1]):
        delta = balanced[:, -1]-balanced[:, col]
        versus[base] = dict(pp=float(delta.mean()*100),
                            ci=estimates(delta, list(full), .05)["ci"])
    return dict(cells=overall, names=len(full),
                interactions=sum(len(g) for v in full.values() for g in v),
                singletons=sum(len(g) == 1 for v in full.values() for g in v),
                balanced=ave, versus=versus)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "fit", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    validate(args.data, args.fit)
    data = {k: tabulate(*read_case(args.data, args.fit, k)[:2]) for k in ("main", "offset")}
    assert all(v["names"] == 28 for v in data.values())
    dump(args.output, dict(**data, post_hoc=True, code=digest(Path(__file__))))
    print(data["main"]["balanced"])
    print(data["main"]["versus"])
