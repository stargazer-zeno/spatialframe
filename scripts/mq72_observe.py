"""Build an answer-free, screen-ordered bank of joint measurements for MQ72.

python -B scripts/mq72_observe.py BASE MQ8 MQ37_RUN LOWER MQ65 MQ69 NEW
No target responses are decoded except prior pose order. Outputs private rows.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, candidate, checked, pair
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan, components
from mq31_chains import extract, select
from mq39_inputs import rows
from mq61_score import array
from mq64_data import archive
from mq66_predict import CAP
from mq69_data import LOWER
from mq70_predict import PINS

PARTS = ("hand", "foot", "leg")
FIELDS = ("height", "bend", "heel", "head", "hip", "knee", "middle")
N = 609


def angle(a, b, c):
    """Absolute flexion in degrees. A straight limb scores zero."""
    if any(t is None for t in (a, b, c)):
        return None
    x, y = np.subtract(b, a), np.subtract(c, b)
    if not np.linalg.norm(x) or not np.linalg.norm(y):
        return None
    return float(np.degrees(np.arctan2(abs(x[0]*y[1]-x[1]*y[0]), x @ y)))


def measurements(pts, size, part):
    """Return the anatomical order code separately from unsigned side features."""
    require(np.shape(pts) == (133, 3) and np.isfinite(pts).all(), "joints")
    w, h = size
    def point(i):
        x, y, s = pts[i]
        return (x, y) if 0 <= x < w and 0 <= y < h and s >= .5 else None

    body = extract(pts, size, "coco133")
    hand = part == "hand"
    if hand:
        _, left = pair(pts, w, h)
        centers = [candidate(pts, i, w, h) for i in (0, 1)]
    else:
        value = select(body, size, part, "middle")
        left = None if value is None else int(value[0][0][0] > value[0][1][0])
        centers = value[0] if value is not None else []
    values = np.full((2, len(FIELDS)), np.nan)
    if left is None:
        return 0, values
    # All targets use the identical reference set for both sides.
    for col, side in enumerate((left, 1-left)):
        ankle, toe, heel = (body[k][side] for k in ("ankle", "toe", "heel"))
        a, b, c = (point(i+side) for i in ((5, 7, 9) if hand else (11, 13, 15)))
        end = centers[side] if part != "leg" else ankle
        if end is not None:
            values[col, 0] = -end[1]/h
        bend = angle(a, b, c)
        if bend is not None:
            values[col, 1] = bend
        if not hand and toe and heel and np.linalg.norm(np.subtract(toe, heel)):
            values[col, 2] = (toe[1]-heel[1])/np.linalg.norm(np.subtract(toe, heel))
        if hand:
            for k, targets in enumerate(((point(0),), body["hip"], body["knee"])):
                if all(t is not None for t in targets):
                    values[col, 3+k] = -min(np.linalg.norm(np.subtract(end, t))
                                             for t in targets)/h
        if b is not None:
            values[col, 6] = -b[1]/h
    return 1-2*left, values


def run(base, teacher, prior, cap, lower, old, root):
    archive(old/"data", PINS["data"])
    archive(lower/"data", LOWER)
    verify(cap, {"seal.json": CAP})
    public, idx, folds, parts = plan(base)
    meta = array(old/"data/meta.npz")
    ids = meta["ids"]
    np.testing.assert_array_equal(meta["group"], components(public, idx)[ids])
    np.testing.assert_array_equal(meta["part"], parts[ids])
    require(len(ids) == N and len({public[i]["sha"] for i in ids}) == N, "photographs")
    cases = [(i, im["sha"], im["size"], p) for i, im, p, _ in rows(base, teacher, prior, "full")]
    common = array(lower/"data/common.npz")
    raw, diag = (checked(cap, k+".jsonl", "seal.json") for k in ("raw", "diagnostics"))
    for i, r, d in zip(common["ids"], raw, diag, strict=True):
        require(d["selection"]["frame"]["index"] == 0 and not d["subject_verified"], "frame")
        cases.append((i, r["sha"], r["boxes"][0][2:], r["joints"][0]))
    p, xs, order = [], [], []
    for j, (i, sha, size, pts) in enumerate(cases):
        require(ids[j] == i and public[i]["sha"] == sha, "image binding")
        h, features = measurements(pts, size, parts[i])
        xs.append(features)
        order.append(h)
        p.append(public[i]["question"])
    for k in ("q4", "q8"):
        with np.load(old/"data"/f"{k}_mirror.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["h"], order)
    store = root/"observe"
    store.mkdir()
    np.savez(store/"bank.npz", part=parts[ids], text=np.array(p), fold=folds[ids], h=order,
             group=meta["group"], tools=xs)
    audit = {}
    for part in PARTS:
        mask = np.array(parts[ids] == part)
        a = np.array(xs)[mask]
        counts = np.isfinite(a).all(1).sum(0).tolist()
        audit[part] = dict(n=int(mask.sum()), pairs=int(np.count_nonzero(np.array(order)[mask])),
                           tools=dict(zip(FIELDS, counts)))
    print(audit)
    dump(store/"coverage.json", audit)
    dump(store/"seal.json", dict(code=digest(Path(__file__)), inputs=[PINS["data"], LOWER, CAP],
         files={p.name: digest(p) for p in store.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "teacher", "prior", "cap", "lower", "old", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
