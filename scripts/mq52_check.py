"""Independent checks of prespecified ratios and descriptive change decomposition.

python -B scripts/mq52_check.py KEY INPUTS PILOT REVIEW OUTPUT.json
Run only after mq52_review. No labels or classifier fit.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq52_pilot import INPUT


def fraction(delta):
    require(delta.ndim == 3 and delta.shape[1] == 2 and np.isfinite(delta).all(), "changes")
    common = delta.mean(1)
    total = (delta**2).sum((1, 2))
    residual = ((delta-common[:, None])**2).sum((1, 2))
    np.testing.assert_allclose(total, residual+2*(common**2).sum(1), rtol=1e-10)
    return np.divide(residual, total, out=np.zeros_like(residual), where=total > 0)


def describe(x):
    return dict(n=len(x), min=float(np.min(x)), median=float(np.median(x)), max=float(np.max(x)))


def run(key, inputs, pilot, review, output):
    require(digest(inputs/"seal.json") == INPUT, "unrecognized inputs")
    verify(inputs, load(inputs/"seal.json")["files"])
    verify(pilot, load(pilot/"seal.json")["files"])
    ref = load(review)
    require(key == ref["key"] and load(pilot/"config.json")["source"] == INPUT, "pilot source")
    rows = [r for r in load(inputs/(key+".json")) if r["pilot"] and r["uv"]]
    exact = np.array([len(r["original"]) == r["donor_size"] for r in rows])
    require(len(rows) == 14 and exact.sum() == 11 and [r["i"] for r in rows] ==
            [load(pilot/f"row{j:02}.json")["i"] for j in range(14)], "row binding")
    raw = np.stack([np.load(pilot/f"slot{j:02}.npy", allow_pickle=False) for j in range(14)])
    require(raw.shape == (14, 4, 2, 2560 if key == "q4" else 4096), "width")
    norm = lambda x: np.sqrt(np.einsum("ij,ij->i", x, x))
    base = np.maximum(norm(raw[:, 0, 1]-raw[:, 0, 0]), 1e-12)
    ratios = {}
    for k, a, b in [("query_null", 0, 1), ("query_wrong", 0, 2), ("suffix_null", 3, 1)]:
        v = raw[:, a]-raw[:, b]
        ratios[k] = norm(v[:, 0]-v[:, 1])/base
        for field, value in ref["ratios"][k].items():
            np.testing.assert_allclose(describe(ratios[k])[field], value, atol=1e-10, rtol=0)
    joint = np.sum(np.minimum(ratios["query_null"], ratios["query_wrong"]) > .001)
    require(ref["joint"] == joint and ref["passed"] ==
            (joint >= 12 and max(ratios["suffix_null"]) <= .0001), "gate")
    delta = raw[:, 0]-raw[:, 2]
    pct = fraction(delta)
    d = dict(key=key, exact_size=describe(pct[exact]), all_size=describe(pct),
             zero_change=int(np.sum(~delta.any(axis=(1, 2)))),
             wrong_exact=describe(ratios["query_wrong"][exact]))
    print(d)
    dump(output, d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=["q4", "q8"])
    for name in ("inputs", "pilot", "review", "output"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
