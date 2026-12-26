"""Fit one shared position scorer with training-only interventions for MQ56.

Library for mq56_fit and synthetic tests. The deployed predictor takes only
the original question at the original pair. Body order is applied externally.
"""
import numpy as np

from mq16_fit import require
from mq25_score import sign

ARMS = ("joint", "plain", "repeat", "shuffle", "question", "position", "linear")


def roll(parts, groups, ids, match):
    """Permute auxiliary observations within training and body part only."""
    order = np.arange(len(parts))
    for part in np.unique(parts):
        rows = np.flatnonzero((parts == part) & match)
        if len(rows) == 0:
            continue
        rows = rows[np.lexsort((ids[rows], groups[rows]))]
        order[rows] = np.roll(rows, len(rows)//2)
    require(len(np.unique(order)) == len(parts) and (groups[order][match] != groups[match]).all()
            and (parts[order] == parts).all(), "invalid shuffle")
    return order


def aux(v, name, order, match):
    """v has row, Q/W, original/translated and optionally embedding axes."""
    a, b, c, d = v[:, 0, 0], v[:, 1, 0], v[:, 0, 1], v[:, 1, 1]
    if name == "repeat":
        return a.copy()
    if name == "question":
        target = (a-b)/np.sqrt(2.)
    elif name == "position":
        target = (a-c)/np.sqrt(2.)
    else:
        require(name in ("joint", "shuffle"), "auxiliary arm")
        target = (a-b-c+d)*.5
        if name == "shuffle":
            target = target[order]
    target[~match] = a[~match]
    return target


def ridge(z, t, penalty):
    require(z.ndim == 2 and t.shape == (len(z),) and np.isfinite(z).all()
            and np.isfinite(t).all() and penalty > 0, "training matrix")
    gram = z @ z.T
    gram.flat[::len(z)+1] += penalty
    dual = np.linalg.solve(gram, t)
    w = z.T @ dual
    np.testing.assert_allclose(z @ w+penalty*dual, t, rtol=1e-8, atol=1e-8)
    return w


def fit(x, m, target, match, part, group, ids):
    n = len(x)
    require(x.ndim == 4 and x.shape[:3] == m.shape == (n, 2, 2) and n > 1 and
            target.shape == match.shape == part.shape == group.shape == ids.shape == (n,)
            and match.dtype == bool and np.isin(target, [-1, 1]).all() and
            np.isfinite(m).all() and np.isfinite(x).all() and n == len(set(ids)), "shape or labels")
    a = x[:, 0, 0]
    b = np.tanh(m*.5)
    penalty = float(np.sum(a*a)/n)
    order = roll(part, group, ids, match)
    residual = target-b[:, 0, 0]
    heads = dict(plain=ridge(a, residual, penalty), linear=ridge(a, target, penalty))
    for name in ("joint", "repeat", "shuffle", "question", "position"):
        z = np.concatenate((a, aux(x, name, order, match)))/np.sqrt(2.)
        t = np.concatenate((residual, target-aux(b, name, order, match)))/np.sqrt(2.)
        heads[name] = ridge(z, t, penalty)
    np.testing.assert_allclose(heads["plain"], heads["repeat"], atol=1e-10, rtol=1e-8)
    return heads, penalty, order


def deploy(x, m, heads):
    """Only an unshifted observation of the original question may enter here."""
    require(x.ndim == 2 and m.shape == (len(x),) and set(heads) == set(ARMS)
            and np.isfinite(x).all() and np.isfinite(m).all(), "inference inputs")
    return {k: x @ heads[k]+(0 if k == "linear" else np.tanh(m*.5)) for k in ARMS}


def split(data, j):
    mask = data["valid"]
    folds = data["fold"][mask]
    tr, te = folds != j, folds == j
    require(tr.any() and te.any() and all(set(data[g][mask][tr]).isdisjoint(data[g][mask][te])
            for g in ("group", "linked")), "held-out source")
    return tr, te


def cross(data, truth):
    keep = data["valid"]
    positions = np.flatnonzero(keep)
    order = data["h"][keep]
    x, m = data["x"], data["m"]
    require(len(positions) == len(x) == len(m) and np.isin(order, [-1, 1]).all(), "coverage")
    scores = {k: np.full(len(x), np.nan) for k in ARMS}
    weights, config = {}, []
    for j in range(4):
        tr, te = split(data, j)
        y = truth[positions[tr]]*order[tr]
        heads, penalty, perm = fit(x[tr], m[tr], y, *(data[k][keep][tr] for k in
                                      ("match", "part", "group", "ids")))
        held = deploy(x[te, 0, 0], m[te, 0, 0], heads)
        for k in ARMS:
            weights[f"{j}_{k}"] = heads[k]
            scores[k][te] = held[k]
        weights[f"{j}_order"] = perm
        config.append(dict(fold=j, fit=int(tr.sum()), held=int(te.sum()), penalty=penalty))
    pred = {k: data["BBh"].copy() for k in ARMS}
    for k in ARMS:
        require(np.isfinite(scores[k]).all(), "missing predictions")
        pred[k][keep] = sign(scores[k])*order
    require(np.array_equal(pred["plain"], pred["repeat"]), "duplication mismatch")
    return pred, scores, weights, config
