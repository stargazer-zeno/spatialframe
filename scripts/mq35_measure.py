"""Paired MQ35 summaries for mq35_run, using fixed predictions and training labels."""
import numpy as np

from mq16_fit import require
from mq34_stats import effect
from mq35_swap import edges, AXES, CONDITIONS

LIMITS = {"H": (2, 0), "BBh": (0, 2), "color": (1, 2), "option": (2, 1),
          "SA_high": (1, 2), "SA_low": (2, 1), "both": (2, 2), "SA_both": (2, 2)}
PRIMARY = ("M", "option", "SA_high", "BBh")
TESTS = {"color": PRIMARY, "shared_color": ("M",), "shared_all": ("M",),
         "option": ("M", "SA_low"), "both": ("M", "SA_both")}


def compare(x, y, weights, groups):
    return dict(mean=effect(weights, groups, x.mean(1), y.mean(1)),
                all=effect(weights, groups, x.all(1), y.all(1)),
                cells=(x.sum(0)-y.sum(0)).tolist())


def score(pred, y, clusters):
    n, h = len(y), pred["h"]
    require(y.shape == clusters.shape == h.shape == (n,) and np.isin(y, (-1, 1)).all()
            and np.isin(h, (-1, 0, 1)).all() and np.count_nonzero(h), "population")
    k = int(np.count_nonzero(h))
    _, groups = np.unique(clusters, return_inverse=True)
    g = int(groups.max()+1)
    weights = np.random.default_rng(20261226).multinomial(g, np.full(g, 1/g), size=10000)
    methods, hits = {}, {}
    for key in CONDITIONS:
        v = pred[key]
        require(v.shape == (n, 4) and np.isin(v, (-1, 0, 1)).all()
                and np.array_equal(v[h == 0], pred["H"][h == 0]), "invalid prediction")
        hit = hits[key] = v == y[:, None]
        low, high = LIMITS.get(key, (1, 1))
        methods[key] = dict(mean=float(hit.sum(0).mean()), all=int(hit.all(1).sum()),
                            cells=hit.sum(0).tolist(), unanswered=int((v == 0).sum()),
                            unstable=int((v != v[:, :1]).any(1).sum()),
                            stable_wrong=int((~hit.any(1) & (v == v[:, :1]).all(1)).sum()),
                            low=low*k+2*(n-k), high=high*k)
    contrasts = {a: {b: compare(hits[a], hits[b], weights, groups) for b in baselines}
                 for a, baselines in TESTS.items()}
    diagnostics = {axis: edges(pred["grid"], h, axis) for axis in AXES}
    supported = all(contrasts["color"][b][stat]["ci"][0] > 0
                    for b in PRIMARY for stat in ("mean", "all"))
    return dict(n=n, groups=g, candidates=k, methods=methods, contrasts=contrasts,
                diagnostics=diagnostics, upgrade=bool(supported))


def decision(results):
    diagnostics = [r["diagnostics"]["color"] for r in results.values()]
    dominant = "mixed_or_inconclusive"
    for name in ("input_only", "head_only"):
        if all(2*d["changed_edges"][name] > d["changed"] for d in diagnostics):
            dominant = name
    return dict(priority=dominant, upgrade=all(r["upgrade"] for r in results.values()))
