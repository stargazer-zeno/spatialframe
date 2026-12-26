"""Fit MQ20 question calibration inside each outer training split only.

Usage: python -B scripts/mq20_fit.py MQ16 NEW_DIRECTORY.
Seals all head parameters, single-image scores, text offsets and null controls
before the scoring command evaluates outcomes. Inputs are training data only.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, verify
from mq16_order import train_views
from mq16_features import MODES, SEED

N_NULL = 999
METHODS = ('base', 'constant', 'part', 'subtract', 'unbalanced', 'question')
FOLDS = (0, 1, 2, 3)


def keys_for(rows):
    ids = {}
    return np.array([ids.setdefault((r['question'], tuple(r['options'])), i)
                     for i,r in enumerate(rows)], dtype=int)


def fit_head(x, y, canon, train):
    """Slice before fitting. Text location and scale use unique training prompts."""
    first, swap, text = x
    w, b = train_views(first[train], swap[train], y[train])
    t = text[np.unique(canon[train])] @ w + b
    return np.r_[w, b, t.mean(), t.std()]


def project(head, x, canon, ids):
    w = head[:-3]
    b, mu, sd = head[-3:]
    image = np.column_stack([v[ids] @ w + b for v in x[:2]])
    text = x[2][canon[ids]] @ w + b
    raw = x[2][ids] @ w + b

    def standardize(t):
        return (t - mu) / sd if sd > 0 else np.zeros_like(t)
    return image, standardize(text), text - mu, standardize(raw)


def centers(values, key, y=None):
    """One value per prompt. Without y this includes singleton questions."""
    groups = defaultdict(list)
    for i,g in enumerate(key):
        groups[g].append(i)
    rows, targets = [], []
    for ids in groups.values():
        if y is None:
            val = values[ids].mean()
        else:
            a = np.asarray(ids)
            left, right = a[y[a] < 0], a[y[a] > 0]
            if not len(left) or not len(right):
                continue
            val = (values[left].mean() + values[right].mean()) / 2
        rows.append(ids[0])
        targets.append(val)
    return np.array(rows, int), np.asarray(targets, float)


def line(z, c):
    """Intercept and nonnegative slope, one row per fit and equal prompt weights."""
    z = np.atleast_2d(z)
    require(len(c) > 0 and z.shape[1] == len(c), 'calibration shapes')
    centered = z - z.mean(1, keepdims=True)
    var = (centered ** 2).sum(1)
    beta = np.divide(centered @ (c - c.mean()), var, out=np.zeros_like(var), where=var>0)
    beta = np.maximum(beta, 0)
    return np.column_stack([c.mean() - beta * z.mean(1), beta])


def null_text(z, split, parts, held, draws):
    """Permute training prompt values within each inner validation fold and part."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, held]))
    result = np.tile(z, (draws, 1))
    mobile = 0
    for fold, part in sorted(set(zip(split, parts))):
        ids = np.flatnonzero((split == fold) & (parts == part))
        if len(ids) > 1:
            result[:, ids] = rng.permuted(result[:, ids], axis=1)
            mobile += len(ids)
    return result, mobile


def estimate(z, m, y, keys, parts, folds, held, draws=N_NULL):
    """Only call with rows from the outer training fold."""
    require(not np.any(folds == held), 'outer fold in calibration')
    reps, c = centers(m, keys, y)
    all_reps, all_c = centers(m, keys)
    x = z[reps]
    random, mobile = null_text(x, folds[reps], parts[reps], held, draws)
    offsets = {str(part):float(c[parts[reps] == part].mean()) for part in set(parts[reps])}
    info = dict(n=len(y), eligible=len(reps), prompts=len(all_reps), mobile=mobile,
                constant=float(c.mean()), part=offsets, question=line(x,c)[0].tolist(),
                unbalanced=line(z[all_reps],all_c)[0].tolist())
    return info, line(random,c)


def apply(info, null, parts, z, delta, raw_z):
    """Prediction uses a prompt and the fitted calibration, never the image pair."""
    a,b = info["question"]
    g,h = info["unbalanced"]
    mean = info["constant"]
    return dict(base=np.zeros(len(z)), constant=np.full(len(z),mean),
                part=np.array([info["part"].get(str(p),mean) for p in parts]),
                subtract=delta, unbalanced=g+h*z, question=a+b*z,
                uncached=a+b*raw_z, z=z,
                null=null[:, :1] + null[:, 1:] * z[None, :])


def outer(x, y, canon, parts, fold, held, pool, draws=N_NULL):
    """Reuse heads only by their exact fitting fold set. The pool is per model."""
    require(np.array_equal(fold,fold[canon]) and np.array_equal(parts,parts[canon]),
            "prompt crosses folds or parts")
    others = tuple(j for j in FOLDS if j != held)
    tr = fold != held
    test = np.flatnonzero(~tr)

    def head(group):
        require(held not in group, 'forbidden training fold')
        if group not in pool:
            pool[group] = fit_head(x,y,canon,np.isin(fold,group))
        return pool[group]

    m, z = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for j in others:
        ids = np.flatnonzero(fold == j)
        params = head(tuple(k for k in others if k != j))
        score, z[ids], _, _ = project(params, x, canon, ids)
        m[ids] = score.mean(1)
    require(np.isfinite(m[tr]).all() and np.isfinite(z[tr]).all(), "inner coverage")
    info, null = estimate(z[tr],m[tr],y[tr],canon[tr],parts[tr],fold[tr],held,draws)
    image, tz, dt, raw_z = project(head(others), x, canon, test)
    preds = apply(info,null,parts[test],tz,dt,raw_z)
    return test, dict(image=image, **preds), info, null


def experiment(base, out):
    start = time.monotonic()
    rows, index, y, folds, archives, _ = verify(base)
    canon = keys_for(rows)
    parts = np.array([r["part"] for r in index])
    require(len(np.unique(canon)) == 605, "prompt inventory")
    out.mkdir()
    seal = dict(seed=SEED, draws=N_NULL, numpy=np.__version__, python=sys.version.split()[0],
                plan=digest(base/'plan/seal.json'), code=digest(Path(__file__)),
                summaries={}, sources={}, files={})
    for model, (h, *_) in archives.items():
        seal["sources"][model] = digest(base/model/"seal.json")
        x = tuple(h[MODES.index(mode),:,-1].astype(float) for mode in ("native","swap","text"))
        pool, params, info, values = {}, {}, [], {}
        for held in FOLDS:
            ids, outputs, local, null = outer(x, y, canon, parts, folds, held, pool)
            info.append(local)
            params[f"null_{held}"] = null
            for key,v in outputs.items():
                if key == "null":
                    if key not in values:
                        values[key] = np.full((N_NULL,len(y)), np.nan)
                    values[key][:,ids] = v
                else:
                    if key not in values:
                        values[key] = np.full((len(y),*v.shape[1:]), np.nan)
                    values[key][ids] = v
        require(set(pool) == {k for size in (2,3) for k in combinations(FOLDS,size)},
                "wrong fold combinations")
        params.update({"train_" + "".join(map(str,k)):v for k,v in pool.items()})
        for role, arrays in [("predictions",values),("parameters",params)]:
            require(all(np.isfinite(v).all() for v in arrays.values()), "non-finite array")
            dest = out / f"{model}.{role}.npz"
            np.savez(dest, **arrays)
            seal["files"][dest.name] = digest(dest)
        seal["summaries"][model] = info
        print(model, len(pool), "heads", [s["eligible"] for s in info], "calibration prompts")
    seal["seconds"] = time.monotonic() - start
    dump(out/'seal.json',seal)
    print(out/'seal.json',seal["seconds"])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    experiment(args.base,args.out)
