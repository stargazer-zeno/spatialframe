"""Paired order/color robustness diagnostics used by mq34_score."""
import numpy as np

from mq16_fit import require
from mq34_joint import METHODS

CONTROLS = ("H", "SA", "fixed", "BBh")


def effect(weights, groups, x, y):
    delta = x.astype(float)-y
    by = np.bincount(groups, weights=delta)
    d = (weights @ by)/(weights @ np.bincount(groups))
    return dict(points=100*float(delta.mean()), ci=(100*np.quantile(d, [.025, .975])).tolist(),
                gains=float(delta[delta > 0].sum()), losses=float(-delta[delta < 0].sum()))


def score(pred, y, clusters):
    n = len(y)
    require(n and y.shape == clusters.shape == pred["h"].shape and np.isin(y, (-1, 1)).all(),
            "invalid scoring population")
    _, group = np.unique(clusters, return_inverse=True)
    g = group.max()+1
    draws = np.random.default_rng(20261226).multinomial(g, np.full(g, 1/g), size=10000)
    method, hits, effects = {}, {}, {}
    h = pred["h"]
    for k in METHODS:
        v = pred[k]
        require(v.shape == (n, 4) and np.isin(v, (-1, 0, 1)).all()
                and np.array_equal(v[h == 0], pred["H"][h == 0]), "bad output or fallback")
        hit = hits[k] = v == y[:, None]
        method[k] = dict(cells=hit.sum(0).tolist(), mean=float(hit.sum(0).mean()),
                         all=int(hit.all(1).sum()), unanswered=int((v == 0).sum()),
                         unstable=int((v != v[:, :1]).any(1).sum()),
                         first_axis=int((v[:, :2] != v[:, 2:]).any(1).sum()),
                         second_axis=int((v[:, ::2] != v[:, 1::2]).any(1).sum()))
    for k in CONTROLS:
        m, c = hits["M"], hits[k]
        delta = m.astype(float)-c
        effects[k] = dict(mean=effect(draws, group, m.mean(1), c.mean(1)),
                          all=effect(draws, group, m.all(1), c.all(1)),
                          cells=delta.sum(0).tolist(),
                          contribution={str(j): float(delta[h == j].sum()/4) for j in (-1, 0, 1)})
    passed = all(min(effects[k]["cells"]) > 0 and
                 all(effects[k][a]["ci"][0] > 0 for a in ("mean", "all")) for k in ("BBh", "SA"))
    return dict(n=n, groups=int(g), fallback=int((h == 0).sum()), left_first=int((h == 1).sum()),
                methods=method, M_minus=effects, robust=bool(passed))
