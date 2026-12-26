"""MQ36 pair calibration on archived scores, called by mq36_run.

fit sees paired ten-token responses from the other folds only.
predict sees just one ten-token response and its ring assignment.
"""
import numpy as np

from mq16_fit import require
from mq25_score import sign
from mq28_heads import PENALTY

ARMS = ("zero", "constant", "scalar", "paired")
SEED = 20261226
SHUFFLES = 499


def features(z, j):
    require(j in (0, 1) and z.ndim == 2 and z.shape[1] == 10 and np.isfinite(z).all(), "logits")
    logsum = np.logaddexp.reduce
    r = logsum(z[:, 8:10], 1) - logsum(z[:, 6:8], 1)
    t = np.full(len(r), 1-2*j)
    x = np.column_stack((r, abs(r), t, t*r, t*abs(r)))
    colors = logsum(z[:, 6:], 1)
    rich = np.column_stack((x, z[:, 6]-z[:, 7], z[:, 8]-z[:, 9],
                            colors-logsum(z[:, :2], 1), colors-logsum(z[:, 2:6], 1),
                            z[:, 1]-z[:, 0], logsum(z[:, 4:6], 1)-logsum(z[:, 2:4], 1)))
    return r, x, rich


def ridge_columns(x, y):
    """Same standardization as MQ28, sharing one solve across true and null targets."""
    require(x.ndim == y.ndim == 2 and len(x) == len(y) > 1 and
            np.isfinite(x).all() and np.isfinite(y).all(), "regression input")
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 1e-12, scale, 1.)
    s = (x-mean)/scale
    b = np.linalg.solve(s.T@s + PENALTY*len(x)*np.eye(x.shape[1]), s.T@(y-y.mean(0)))
    b /= scale[:, None]
    return np.vstack((b, y.mean(0)-mean@b))


def targets(a, b, k, shuffles):
    """Every shuffled (a_i,b_j) pair gets the same target on both of its rows."""
    require(k in range(4) and shuffles > 0 and a.shape == b.shape == (len(a),), "pairing")
    n = len(a)
    rng = np.random.default_rng([SEED, k])
    order = rng.permuted(np.tile(np.arange(n), (shuffles, 1)), axis=1)
    ab = (a[None, :] + b[order])/2
    ba = np.empty_like(ab)
    np.put_along_axis(ba, order, ab, axis=1)
    return np.column_stack((np.tile((a+b)/2, 2), np.hstack((ab, ba)).T))


def fit(z, k, shuffles=SHUFFLES):
    require(z.ndim == 3 and z.shape[1:] == (2, 10) and len(z) > 1, "paired scores")
    a, x, u = features(z[:, 0], 0)
    b, y, v = features(z[:, 1], 1)
    d = targets(a, b, k, shuffles)
    return dict(constant=np.array(d[:, 0].mean()), scalar=ridge_columns(np.vstack((x, y)), d[:, :1]),
                paired=ridge_columns(np.vstack((u, v)), d))


def predict(z, j, params):
    r, x, u = features(z, j)
    def apply(v, w):
        return v @ w[:-1] + w[-1]
    rich = apply(u, params["paired"])
    d = np.column_stack((np.zeros_like(r), np.full_like(r, params["constant"]),
                         apply(x, params["scalar"]), rich))
    return 2*d-r[:, None]


def crossfit(z, f, g, shuffles=SHUFFLES):
    require(z.shape == (len(f), 2, 10) and f.shape == g.shape == (len(f),)
            and set(f) == set(range(4)), "folds")
    out = np.empty((len(z), 2, len(ARMS)+shuffles))
    saved = {}
    for k in range(4):
        train, test = f != k, f == k
        require(not set(g[train]).intersection(g[test]), "group leakage")
        p = fit(z[train], k, shuffles)
        for j in (0, 1):
            out[test, j] = predict(z[test, j], j, p)
        saved.update({f"fold{k}_{name}": w for name, w in p.items()})
    require(np.isfinite(out).all(), "invalid imputation")
    return out, saved


def combine(s, r, counter, h, j, own, opposite):
    """One low-cap question, one marked image, two fixed heads and the estimated flip."""
    n = len(s)
    require(j in (0, 1) and s.shape == r.shape == h.shape == (n,) and
            np.isin(h, [-1, 1]).all() and counter.ndim == 2 and len(counter) == n
            and own.shape == opposite.shape == (n, 3) and
            all(np.isfinite(v).all() for v in (s, r, counter, own, opposite)), "fusion input")
    orient = (1-2*j)*h
    observed = s*own[:, 0] + r*orient*own[:, 1] + own[:, 2]
    base = s*opposite[:, 0] + opposite[:, 2]
    inferred = base[:, None]-counter*(orient*opposite[:, 1])[:, None]
    return sign((observed[:, None]+inferred)/2).astype(np.int8)
