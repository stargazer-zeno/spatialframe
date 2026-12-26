"""Lexical transport masks and nested linear diagnostics for mq40_fit.

All row numbers here are local to the 324 hand questions. The marker arrays
are aligned to the 240-row intersection. No held fold labels enter a fit.
"""
from itertools import combinations
import re

import numpy as np

from mq16_fit import require
from mq25_data import SEED
from mq25_fit import FOLDS
from mq25_heads import affine, apply
from mq25_score import sign
from mq30_fit import calibrate, transfer
from mq34_joint import METHODS

REPEATS = 9
AXES = ("hold", "role")
CELLS = ("XX", "XR", "RX", "RR")


def bins(prompts):
    patterns = (r"\b(?:hold|holds|held|holding)\b", r"\b(?:man|woman)\b")
    return {axis: np.array([bool(re.search(pattern, q, re.I)) for q in prompts])
            for axis, pattern in zip(AXES, patterns)}


def masks(target, groups, folds, usable, direction):
    require(target.dtype == usable.dtype == bool and len(np.unique(target)) == 2
            and target.shape == groups.shape == folds.shape == usable.shape, "layout")
    require(set(folds) == set(FOLDS), "fold count")
    for g in np.unique(groups):
        require(len(np.unique(folds[groups == g])) == 1, "cross-fold group")
    exclude = np.isin(groups, groups[target])
    pool = [~exclude]
    strata = 2*folds + usable.astype(int)
    for r in range(REPEATS):
        rng = np.random.default_rng([SEED, direction, r])
        mixed = np.zeros_like(target)
        for s in np.unique(strata):
            ids = np.flatnonzero(strata == s)
            count = np.count_nonzero(~exclude[ids])
            mixed[rng.choice(ids, count, replace=False)] = True
        require(np.array_equal(np.bincount(strata[mixed]), np.bincount(strata[~exclude])),
                "unmatched size")
        pool.append(mixed)
    return np.stack(pool)


def linear(x, y, folds, use, index):
    """Each map omits one outer fold or one outer and one inner fold."""
    scores, pars = {}, {}
    for size in (1, 2):
        for omit in combinations(FOLDS, size):
            train = use & ~np.isin(folds, omit)
            require(train.sum() >= 2 and not np.isin(folds[train], omit).any(), "outer leak")
            w = affine(x[train], y[train, None])
            scores[omit] = apply(x[index], w)[..., 0]
            pars["omit"+"".join(map(str, omit))] = w[:, 0]
    return scores, pars


def joint(scores, y, folds, use, marker):
    index, a, u, h = marker
    f = folds[index]
    n = len(index)
    require(len(set(index)) == n and set(f) == set(FOLDS), "marker index")
    pred = {k: np.zeros((n, 4), np.int8) for k in METHODS}
    pars = {}
    for k in FOLDS:
        tr = use[index] & (h != 0) & (f != k)
        val = f == k
        require(tr.sum() >= 2 and not (tr & val).any(), "calibration split")
        s = scores[k,].copy()
        for j in FOLDS:
            if j != k:
                s[f == j] = scores[tuple(sorted((j, k)))][f == j]
        w = calibrate(s[tr], a[tr], u[tr], h[tr], y[index[tr]])
        pars.update({f"fold{k}_{key}": v for key, v in w.items()})
        pred["H"][val] = sign(s[val].mean(1))[:, None]
        for key, value in transfer(s[val], a[val], u[val], h[val], w).items():
            pred[key][val] = value
    return np.stack([pred[key] for key in METHODS]), pars


def experiment(x, y, folds, pool, marker, target):
    """Only store the targeted side of each transfer, keeping all 4 settings."""
    index = marker[0]
    pars = {}
    result = {c: [] for c in CELLS}
    for r, mask in enumerate(pool):
        values, w = linear(x, y, folds, mask, index)
        pars.update({f"base{r}_{k}": v for k, v in w.items()})
        if r == 0:
            opposite = values
        pairs = {"XX": (opposite, pool[0])} if not r else {
            "XR": (opposite, mask), "RX": (values, pool[0]), "RR": (values, mask)}
        for cell, (s, allowed) in pairs.items():
            decisions, w = joint(s, y, folds, allowed, marker)
            result[cell].append(decisions[:, target[index]])
            pars.update({f"{cell}{r}_{k}": v for k, v in w.items()})
    return {k: np.stack(v) for k, v in result.items()}, pars
