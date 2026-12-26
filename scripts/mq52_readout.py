"""Shared slot scorer for a future full MQ52 training capture.

Library only. Train a fixed linear kernel ridge on non-held-out rows. The pilot
review never calls this module. Inputs are slots, normalized positions and
fold-local supervision. Returns out-of-fold predictions and readout parameters.
"""
import numpy as np
from mq16_fit import require
from mq25_score import sign

ARMS = ("response", "wrong", "query", "null", "geometry")


def features(slots, xy):
    """Slot 1 minus slot 0. xy is normalized to the unit square on the source image."""
    n = len(xy)
    require(slots.ndim == 4 and slots.shape[:3] == (n, 4, 2) and slots.shape[3] > 0 and
            xy.shape == (n, 2, 2) and np.isfinite(slots).all() and
            np.isfinite(xy).all() and (xy >= 0).all() and (xy <= 1).all(), "candidate inputs")
    q, null, w, _ = (slots[:, :, 1]-slots[:, :, 0]).transpose(1, 0, 2)
    return dict(response=q-null, wrong=w-null, query=q, null=null, geometry=xy[:, 1]-xy[:, 0])


def solve(x, target):
    """Dual solution with mean training-kernel diagonal normalized to one."""
    require(x.ndim == 2 and len(x) > 1 and target.shape == (len(x),) and
            np.isin(target, [-1, 1]).all() and np.isfinite(x).all(), "invalid labels or features")
    x = x.astype(np.float64)
    gram = x @ x.T
    scale = float(np.trace(gram)/len(x))
    require(np.isfinite(scale) and scale > 0, "zero training signal")
    alpha = np.linalg.solve(gram/scale+np.eye(len(x)), target)
    beta = x.T @ alpha/scale
    np.testing.assert_allclose(x @ beta, target-alpha, atol=1e-8, rtol=1e-8)
    return beta, scale


def apply(x, order, beta):
    """No label in inference. Conversion to body side is the last operation."""
    require(x.ndim == 2 and x.shape[1] == len(beta) and order.shape == (len(x),) and
            np.isin(order, [-1, 1]).all() and np.isfinite(x).all() and np.isfinite(beta).all(),
            "invalid readout")
    return sign(x @ beta)*order


def cross_fit(slots, xy, order, labels, fallback, fold, components, ids):
    """Features contain only rows with two positions in the exact order of ids.

    The remaining vectors cover the entire population. components must join
    source, image and prompt links before this function is called.
    """
    n = len(order)
    require(all(a.shape == (n,) for a in (order, labels, fallback, fold, components)) and
            np.isin(labels, [-1, 1]).all() and np.isin(order, [-1, 0, 1]).all() and
            np.isin(fallback, [-1, 0, 1]).all() and set(fold) == set(range(4)) and
            np.array_equal(ids, np.flatnonzero(order)) and len(slots) == len(ids), "row alignment")
    x = features(slots, xy)
    pred = {k: fallback.copy().astype(np.int8) for k in ARMS}
    params = {}
    for f in range(4):
        require(set(components[fold == f]).isdisjoint(components[fold != f]), "split leakage")
        train, val = fold[ids] != f, fold[ids] == f
        require(train.any() and val.any(), "empty candidate split")
        tr, te = ids[train], ids[val]
        for name in ARMS:
            z = x[name]
            beta, scale = solve(z[train], labels[tr]*order[tr])
            result = apply(z[val], order[te], beta)
            require(np.array_equal(result, apply(-z[val], -order[te], beta)), "order dependence")
            pred[name][te] = result
            params[f"f{f}_{name}"] = dict(beta=beta.tolist(), scale=scale, n=len(tr))
    return pred, params
