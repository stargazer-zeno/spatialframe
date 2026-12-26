"""Freeze source-only MQ30 readouts, null comparisons and hand calibration.

Usage: python -B scripts/mq30_fit.py MQ16 MQ28 INVENTORY.json NEW.
Only hand question IDs are allowed in the training label reader. Stored
parameters and margins are private. No target labels or pose are imputed.
"""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import check_archive, direct, require, load
from mq25_data import MODELS, MQ16, SEED
from mq25_fit import FOLDS, input_views
from mq25_heads import affine, apply
from mq25_score import sign
from mq28_heads import ridge, infer
from mq29_heads import CELLS
from mq30_data import plan, prior, labels, REPORT, PARTS, MQ28

DRAWS = 499
FUSIONS = ("M", "SA", "BBh", "fixed")
BASIC = ("H", "P", "residual", "native", "text", "majority", "word")


def identity():
    p = Path(__file__)
    names = ("8_data", "16_data", "16_features", "16_fit", "25_fit", "25_heads",
             "25_score", "28_heads", "29_heads", "30_data", "30_fit")
    return dict(mq16=MQ16, mq28=MQ28, protocol=digest(REPORT/"protocol.md"), seed=SEED,
                draws=DRAWS, code={n: digest(p.with_name("mq"+n+".py")) for n in names})


def targets(y, q, k, draws):
    """Unconditional and within-exact-prompt shuffles of eligible training rows."""
    require(len(q) == len(y) and np.isin(y, [-1, 1]).all(), "invalid hand labels")
    global_rng = np.random.default_rng([SEED, k, 0])
    local_rng = np.random.default_rng([SEED, k, 1])
    full = global_rng.permuted(np.tile(y, (draws, 1)), axis=1)
    same = np.tile(y, (draws, 1))
    expected = np.zeros(len(y))
    for text in np.unique(q):
        ids = np.flatnonzero(q == text)
        expected[ids] = y[ids].mean()
        if len(ids) > 1:
            same[:, ids] = local_rng.permuted(same[:, ids], axis=1)
    require(np.all(same.sum(1) == y.sum()) and np.all(full.sum(1) == y.sum()), "null count")
    changed = np.stack([(m != y).sum(1) for m in (full, same)])
    Y = np.column_stack([y, expected, y-expected, full.T, same.T])
    return Y, changed


def features(s, a, u, h, i, j):
    require(np.isin(h, [-1, 1]).all(), "missing candidates")
    b = h[:, None]*u
    return dict(M=np.column_stack([s[:, i], b[:, j]]),
                SA=np.column_stack([s[:, i], a[:, j]]),
                BBh=np.column_stack([b, h]),
                fixed=np.column_stack([s[:, i], -u[:, j]]))


def calibrate(s, a, u, h, y):
    require(np.isin(y, [-1, 1]).all(), "bad supervision")
    cells = [features(s, a, u, h, i, j) for i, j in CELLS]
    return {key: np.stack([ridge(x[key], y) for x in cells]) for key in FUSIONS}


def transfer(s, a, u, h, params):
    """Apply all four settings separately, and fall back to H where h is missing."""
    ok = h != 0
    require(np.isfinite(s).all() and np.isin(h, [-1, 0, 1]).all(), "input validation")
    require(np.isfinite(u[ok]).all() and np.isfinite(a[ok]).all(), "candidate evidence")
    base = np.repeat(sign(s.mean(1))[:, None], len(CELLS), axis=1)
    out = {k: base.copy() for k in FUSIONS}
    for cell, (i, j) in enumerate(CELLS):
        for key, z in features(s[ok], a[ok], u[ok], h[ok], i, j).items():
            out[key][ok, cell] = sign(infer(z, params[key][cell]))
    return out


def nested(x, text, q, folds, hand, y, marked, draws=DRAWS):
    """Rows cover hand, foot and leg. Only the hand subset has nonzero y."""
    require(np.array_equal(hand, y != 0) and set(folds) == set(FOLDS), "training firewall")
    index, a, u, h = marked
    require(hand[index].all() and len(set(index)) == len(index), "marked source")
    f = folds[index]
    n = len(y)
    pars, cache = {}, {}
    out = {k: np.zeros((n, 2)) for k in ("H", "P", "residual")}
    out.update(text=np.zeros(n), majority=np.zeros(n), null=np.zeros((n, 2, draws)),
               changed=np.zeros((4, 2, draws), int), sizes=np.zeros((4, 4), int))
    for k in FOLDS:
        tr, test = hand & (folds != k), folds == k
        Y, counts = targets(y[tr], q[tr], k, draws)
        weights = affine(x[tr], Y)
        primary = weights[:, :3]
        np.testing.assert_allclose(primary[:, 1]+primary[:, 2], primary[:, 0], atol=1e-10, rtol=0)
        pars[f"fold{k}_linear"] = primary
        pred = apply(x[test], primary)
        for j, name in enumerate(("H", "P", "residual")):
            out[name][test] = pred[:, :, j]
        out["majority"][test] = y[tr].mean()
        out["text"][test] = apply(text[test], primary[:, :1])[:, 0]
        out["null"][test] = apply(x[test].mean(1), weights[:, 3:]).reshape(-1, 2, draws)
        out["changed"][k] = counts
        out["sizes"][k] = [tr.sum(), np.sum((f != k) & (h != 0)), test.sum(), np.sum(f == k)]
    for group in combinations(FOLDS, 2):
        tr = hand & np.isin(folds, group)
        w = affine(x[tr], y[tr, None])
        cache[group] = apply(x[index], w)[..., 0]
    for k in FOLDS:
        s = out["H"][index].copy()
        for inner in FOLDS:
            if inner != k:
                group = tuple(i for i in FOLDS if i not in (k, inner))
                s[f == inner] = cache[group][f == inner]
        tr, val = (f != k) & (h != 0), f == k
        fit = calibrate(s[tr], a[tr], u[tr], h[tr], y[index[tr]])
        pars.update({f"fold{k}_{key}": w for key, w in fit.items()})
        for name, v in transfer(s[val], a[val], u[val], h[val], fit).items():
            out.setdefault(name, np.zeros((len(index), 4), np.int8))[val] = v
    require(all(np.isfinite(z).all() for z in [*out.values(), *pars.values()]), "finite decisions")
    return out, pars


def mapping(previous, key, idx, ix):
    index, a, u, h = prior(previous, key, idx)
    loc = np.searchsorted(ix, index)
    require(np.array_equal(ix[loc], index), "marker alignment")
    return loc, a, u, h


def run(source, previous, inventory, dest):
    require(__debug__, "assertions required")
    info = load(inventory)
    require(info["mq16"] == MQ16 and info["mq28"] == MQ28
            and info["protocol"] == identity()["protocol"]
            and info["script"] == identity()["code"]["30_data"], "inventory")
    rows, idx, folds, parts = plan(source)
    ix = np.flatnonzero(np.isin(parts, PARTS))
    y = labels(idx, ("hand",))[ix]
    q = np.array([rows[i]["question"] for i in ix])
    dest.mkdir(parents=True, exist_ok=False)
    for key, model in MODELS.items():
        archive = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x, _, text = input_views(archive, rows)
        views = mapping(previous, key, idx, ix)
        out, params = nested(x[ix], text[ix], q, folds[ix], parts[ix] == "hand", y, views)
        raw = direct(archive[1])
        np.savez(dest/(key+".npz"), index=ix, marked=views[0], **out,
                 native=np.column_stack([raw["native"], raw["swap"]])[ix], word=raw["word"][ix])
        np.savez(dest/(key+"_params.npz"), **params)
        print(key, "train / calibration / evaluation / marked cohort", out["sizes"].tolist())
    dump(dest/"seal.json", dict(sources=identity(), inventory=digest(inventory), models=MODELS,
                                files={p.name: digest(p) for p in dest.glob("*.npz")}))
    print("source only", dest.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "previous", "inventory", "dest"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
