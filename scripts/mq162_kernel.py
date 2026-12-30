"""Matched linear and quadratic kernels for MQ162. Called by mq162_fit.

Build train and query blocks from common per-view products. Centering, scale,
ridge and the free intercept all use training rows alone.
"""
import numpy as np
from mq77_policy import require

GROUP = {"T": "T", "I": "I", "IH": "IH", "IHRV": "IHRV"}
KEYS = tuple(g+s for g in GROUP for s in ("", "2"))+("separate",)
EPS = 1e-8


def normalize(x, scale):
    require(np.isfinite(scale) and scale > 0, "degenerate normalization")
    return x/scale


def centered(g, train):
    """Rows are all inputs, columns are only the current training set."""
    require(g.shape == (len(train), len(train)) and train.dtype == bool and
            1 < train.sum() < len(train), "split")
    col = g[:, train]
    c = col.mean(axis=1)
    x = col-c[:, None]-c[train][None, :]+c[train].mean()
    return normalize(x, x[train].diagonal().mean())


def expand(k, train):
    sq = k*k
    return .5*(k+normalize(sq, sq[train].diagonal().mean()))


def average(views, tag):
    require(tag and all(k in views for k in tag), "unknown view")
    return sum(views[k] for k in tag)/len(tag)


def kernels(grams, train):
    views = {k: centered(g, train) for k, g in grams.items()}
    out = {}
    for k, tag in GROUP.items():
        z = average(views, tag)
        out[k] = z
        out[k+"2"] = expand(z, train)
    out["separate"] = sum(expand(views[x], train) for x in "IHRV")/4
    repeat = average(views, "IIII")
    np.testing.assert_allclose(repeat, out["I"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(expand(repeat, train), out["I2"], atol=1e-12, rtol=0)
    return out


def solve(k, train, y):
    """No held-out answers accepted. Ridge=1, unpenalized intercept."""
    n = int(train.sum())
    require(train.dtype == bool and y.shape == (n,) and 1 < n < len(train) and
            k.shape == (len(train), n) and np.isin(y, (-1, 1)).all(), "training inputs")
    a = k[train]+np.eye(n)
    p, q = np.linalg.solve(a, np.column_stack((y, np.ones(n)))).T
    bias = p.sum()/q.sum()
    w = p-bias*q
    res = max(abs(w.sum()), np.max(abs(a@w+bias-y)))
    scores = k[~train]@w+bias
    require(res < EPS and np.isfinite(scores).all(), "normal equations")
    return scores, np.r_[w, bias], float(res)


def freedom(matrix):
    """Trace of the fitted-value map including the free intercept."""
    c = matrix.mean(0)
    eig = np.linalg.eigvalsh(matrix-c[None, :]-c[:, None]+c.mean())
    require(eig.min() > -EPS, "non-PSD kernel")
    return float(1.+(eig/(eig+1.)).sum())
