"""Report MQ36 held-out opposite-view errors and paired QA differences for mq36_run."""
import numpy as np
from mq16_fit import require
from mq35_measure import compare
from mq36_heads import ARMS, SEED, SHUFFLES

CONTROLS = ("M", "scalar", "BBh")
BASE = ("M", "BBh", "H", "SA", "color")


def draws(groups):
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max()+1)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=10000).astype(float)
    return g, w


def mse_results(raw, predicted, groups):
    n = len(raw)
    require(raw.shape == (n, 2) and predicted.shape == (n, 2, len(ARMS)+SHUFFLES)
            and groups.shape == (n,) and np.isfinite(predicted).all() and np.isfinite(raw).all(),
            "prediction coverage")
    # Each direction targets the actually withheld raw blue-minus-red margin.
    error = (predicted-raw[:, ::-1, None])**2
    loss = error.mean(1)
    means = loss.mean(0)
    pos = ARMS.index("paired")
    null = means[len(ARMS):]
    paired = loss[:, pos]
    g, w = draws(groups)
    reductions = {}
    for i, name in enumerate(ARMS[:-1]):
        delta = loss[:, i]-paired
        boot = (w @ np.bincount(g, weights=delta))/(w @ np.bincount(g))
        reductions[name] = dict(drop=float(delta.mean()), ci=np.quantile(boot, [.025, .975]).tolist())
    count = int((null <= means[pos]).sum())
    passed = count < 25 and all(reductions[k]["ci"][0] > 0 for k in ("constant", "scalar"))
    return dict(n=n, groups=w.shape[1], mse={k: float(means[i]) for i, k in enumerate(ARMS)},
                by_observed_version={k: error[:, :, i].mean(0).tolist() for i, k in enumerate(ARMS)},
                reductions=reductions, shuffled_le=count, shuffles=len(null),
                shuffled_quantiles=np.quantile(null, [0, .025, .5, .975, 1]).tolist(),
                extra_signal=bool(passed))


def evaluate(d, y, groups):
    n, h = len(y), d["h"]
    require(y.shape == groups.shape == h.shape == (n,) and np.isin(y, [-1, 1]).all()
            and np.isin(h, [-1, 0, 1]).all(), "cohort")
    paired = h != 0
    imputation = mse_results(d["raw"], d["predicted"], groups[paired])
    g, w = draws(groups)
    hits, stats = {}, {}
    for key in (*ARMS, *BASE):
        v = d[key]
        require(v.shape == (n, 4) and np.isin(v, [-1, 0, 1]).all() and
                np.array_equal(v[~paired], d["H"][~paired]), "bad decisions")
        hit = hits[key] = v == y[:, None]
        stable = (v == v[:, :1]).all(1)
        stats[key] = dict(mean=float(hit.sum()/4), all=int(hit.all(1).sum()),
                          cells=hit.sum(0).tolist(), unanswered=int((v == 0).sum()),
                          unstable=int((~stable).sum()), sensitive=int((v[:, ::2] != v[:, 1::2]).any(1).sum()),
                          stable_wrong=int((stable & ~hit.any(1)).sum()),
                          by_h={str(j): float(hit[h == j].sum()/4) for j in (-1, 0, 1)})
    contrasts = {k: compare(hits["paired"], v, w, g) for k, v in hits.items() if k != "paired"}
    better = all(contrasts[k][stat]["ci"][0] > 0 for k in CONTROLS for stat in ("mean", "all"))
    better &= (stats["paired"]["stable_wrong"] <= stats["M"]["stable_wrong"] and
               stats["paired"]["sensitive"] < stats["M"]["sensitive"])
    return dict(n=n, groups=w.shape[1], imputation=imputation, methods=stats, contrasts=contrasts,
                by_h={str(j): int((h == j).sum()) for j in (-1, 0, 1)},
                replace=bool(imputation["extra_signal"] and better))
