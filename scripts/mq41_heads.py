"""Weighted two-level MirrorQA regressions used by mq41_fit.

Fix the sample count, feature scale and ridge penalty while changing class
mass. Both orders carry the same weight. Each fit uses training rows only.
"""
from itertools import combinations, product

import numpy as np

from mq16_fit import require
from mq25_fit import FOLDS
from mq28_heads import PENALTY, infer
from mq29_heads import CELLS
from mq30_fit import features, FUSIONS
from mq34_joint import METHODS

MASS = {"L": 1/3, "B": .5, "R": 2/3}
ARMS = ("NN", "CN", "NC", "CC", "BN", "NB") + tuple(i+j for i, j in product(MASS, repeat=2))


def weights(y, mode):
    n = len(y)
    require(y.shape == (n,) and set(y) == {-1, 1} and mode in "NCBLR" and len(mode) == 1,
            "need both classes and valid mode")
    if mode not in MASS:
        return np.ones(n)
    p = MASS[mode]
    right = y == 1
    return n*np.where(right, p/right.sum(), (1-p)/(~right).sum())


def base(x, y, mode):
    """Dual solution with unpenalized intercept and original two-view penalty."""
    n = len(y)
    require(x.ndim == 3 and x.shape[:2] == (n, 2) and np.isfinite(x).all(), "base input")
    w = weights(y, mode)
    rows = x.mean(1)
    center = w @ rows/n
    reg = 2*np.sum((rows-rows.mean(0))**2)/n
    require(reg > 0, "constant base")
    root = np.repeat(np.sqrt(w), 2)
    z = root[:, None]*(x.reshape(2*n, -1)-center)
    mu = w @ y/n
    k = z @ z.T
    k.flat[::2*n+1] += reg
    slope = z.T @ np.linalg.solve(k, root*np.repeat(y-mu, 2))
    return np.append(slope, (0 if mode == "C" else mu)-center@slope)


def calibrator(x, y, mode):
    n = len(y)
    require(x.ndim == 2 and len(x) == n and np.isfinite(x).all(), "calibration input")
    w = weights(y, mode)
    center = w @ x/n
    mu = w @ y/n
    std = x.std(0)
    scale = np.where(std > 1e-12, std, 1.)
    z = (x-center)/scale
    gram = z.T @ (w[:, None]*z)+PENALTY*n*np.eye(x.shape[1])
    slope = np.linalg.solve(gram, z.T @ (w*(y-mu)))/scale
    return np.append(slope, (0 if mode == "C" else mu)-center@slope)


def first(x, y, folds, allowed, index, mode):
    scores, params = {}, {}
    for size in (1, 2):
        for omit in combinations(FOLDS, size):
            use = allowed & ~np.isin(folds, omit)
            coef = base(x[use], y[use], mode)
            scores[omit] = infer(x[index], coef)
            params["omit"+"".join(map(str, omit))] = coef
    return scores, params


def second(scores, y, folds, allowed, marker, mode):
    index, a, u, h = marker
    f, usable = folds[index], h != 0
    require(set(f) == set(FOLDS) and len(set(index)) == len(index)
            and np.isin(h, (-1, 0, 1)).all(), "marker rows")
    out = np.full((len(METHODS), len(h), len(CELLS)), np.nan)
    params = {}
    for k in FOLDS:
        tr = allowed[index] & usable & (f != k)
        val = f == k
        s = scores[k,].copy()
        for j in FOLDS:
            if j != k:
                s[f == j] = scores[tuple(sorted((j, k)))][f == j]
        out[:, val] = s[val].mean(1)[None, :, None]
        test = val & usable
        matrices = [features(s[usable], a[usable], u[usable], h[usable], i, j) for i, j in CELLS]
        for name in FUSIONS:
            coefs = []
            for c, matrix in enumerate(matrices):
                z = matrix[name]
                w = calibrator(z[tr[usable]], y[index[tr]], mode)
                coefs.append(w)
                out[METHODS.index(name), test, c] = infer(z[test[usable]], w)
            params[f"fold{k}_{name}"] = np.stack(coefs)
    require(np.isfinite(out).all(), "incomplete")
    return out, params


def experiment(x, y, folds, allowed, marker):
    params, runs = {}, {}
    for a in "NCBLR":
        scores, pars = first(x, y, folds, allowed, marker[0], a)
        params.update({a+"_"+k: v for k, v in pars.items()})
        for arm in ARMS:
            if arm[0] == a:
                runs[arm], pars = second(scores, y, folds, allowed, marker, arm[1])
                params.update({arm+"_"+k: v for k, v in pars.items()})
    return np.stack([runs[k] for k in ARMS]), params
