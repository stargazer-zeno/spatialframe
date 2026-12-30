"""MQ152 fixed geometry, linear controls and feature ablations.

python -B scripts/mq152_controls.py INPUTS PIN NEW
Fits training folds only. Writes decision indices, coefficients and their seal.
"""
import argparse
from pathlib import Path

import numpy as np

import mq151_rank as rank
import mq152_inputs as data
from mq8_data import digest, dump
from mq77_policy import require

CENTER = (10, 11, 18, 19)
SCALE = (12, 13, 20, 21)
REMOVE = dict(J=(), no_center=CENTER, no_scale=SCALE, neither=CENTER+SCALE)


def designs(z):
    x, extra = z["x"], z["extra"]
    for name, remove in REMOVE.items():
        yield name, np.delete(x, remove, axis=-1)
    yield "relative", np.concatenate((x, extra), axis=-1)
    # Exactly one other hand per box. Its mean and maximum are identical.
    require(np.array_equal(extra[..., :22], extra[..., 22:44]), "same-box multiplicity")
    yield "unique", np.concatenate((x, extra[..., :22], extra[..., 44:]), axis=-1)


def fit(x, y, mask):
    i, pos, neg = np.nonzero((mask & y)[:, :, None] & (mask & ~y)[:, None, :])
    return rank.solve(x[i, pos]-x[i, neg], 1./np.bincount(i)[i])


def choose(scores, mask):
    require(mask.any(axis=1).all()
            and scores.shape == mask.shape and np.isfinite(scores[mask]).all(), "masked score")
    return np.where(mask, scores, -np.inf).argmax(axis=1)


def binding(panels):
    train = panels["visor"]
    matrices = {p: dict(designs(panels[p])) for p in data.PANELS}
    out = {p: dict(geometry=choose(panels[p]["x"][:, :, 2], panels[p]["mask"])) for p in data.PANELS}
    states = {}
    for name, x in matrices["visor"].items():
        heads = {}
        a = np.full(len(x), -1)
        for f in np.unique(train["fold"]):
            test = train["fold"] == f
            w = fit(x[~test], train["y"][~test], train["mask"][~test])
            heads[str(f)] = w
            a[test] = choose(x[test]@w, train["mask"][test])
        require((a >= 0).all(), "missing decision")
        out["visor"][name] = a
        w = fit(x, train["y"], train["mask"])
        states[name] = dict(heads, final=w)
        for p in data.PANELS[1:]:
            out[p][name] = choose(matrices[p][name]@w, panels[p]["mask"])
    return out, states


def symmetric(z):
    a, b = z["x"][:, :, :14].transpose(1, 0, 2)
    return np.column_stack((z["context"], (a+b)/2., abs(a-b)))


def switching(z):
    y = z["delta"]
    states, result = {}, {}
    for name, x in (("spacing", z["base"]), ("context", z["context"]), ("pooled", symmetric(z))):
        heads = {}
        policy = np.zeros_like(y, dtype=bool)
        for f in np.unique(z["fold"]):
            test = z["fold"] == f
            heads[str(f)] = []
            for m, sign in enumerate(y.T):
                train = (~test) & (sign != 0)
                w = rank.solve(x[train]*sign[train, None], np.ones(int(train.sum())))
                policy[test, m] = x[test]@w > 0.
                heads[str(f)].append(w)
        states[name], result[name] = heads, policy
    return result, states


def main(folder, pin, out):
    panels = data.checked(folder, pin)
    out.mkdir()
    decisions, heads = binding(panels)
    decisions["mirror"], mirror = switching(panels["mirror"])
    dump(out/"heads.json", dict(binding=heads, mirror=mirror))
    for name, flags in decisions.items():
        np.savez(out/(name+".npz"), **flags)
        print(name, list(flags))
    dump(out/"seal.json", dict(inputs=pin, code=digest(Path(__file__)),
                               rank=digest(Path(rank.__file__)),
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pin")
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    main(a.folder, a.pin, a.out)
