"""Grouped uncertainty, paired comparisons and prespecified screens for mq91_score.

All intervals resample entire connected components. Comparisons keep paired rows.
"""
import numpy as np
from mq77_policy import require

SEED = 20261227
PARTS = ("hand", "foot", "leg")


def interval(values, group):
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and len(x) == len(group) and np.isfinite(x).all(), "paired rows")
    if not len(x):
        return dict(n=0, groups=0, pp=None, ci=None, lower_positive=False)
    labels, g, sizes = np.unique(group, return_inverse=True, return_counts=True)
    totals = np.bincount(g.reshape(-1), weights=x)
    count = len(labels)
    take = np.random.default_rng(SEED).integers(count, size=(10000, count))
    estimates = 100*totals[take].sum(1)/sizes[take].sum(1)
    lo, hi = np.percentile(estimates, [2.5, 97.5])
    return dict(n=len(x), groups=count, net=int(x.sum()), pp=round(float(100*x.mean()), 4),
                ci=[round(float(lo), 4), round(float(hi), 4)],
                min_drop_net=int(x.sum()-totals.max()), lower_positive=bool(count >= 2 and lo > 0))


def compare(a, b, y, group):
    win, old = (a == y).astype(int), (b == y).astype(int)
    return dict(**interval(win-old, group), correct=int(win.sum()), reference=int(old.sum()),
                gain=int((win > old).sum()), harm=int((old > win).sum()),
                wrong_together=int(((win+old) == 0).sum()), ties=int((a == 0).sum()))


def contrasts(hit):
    require(hit.ndim == 2 and hit.shape[1] == 4 and np.isin(hit, (0, 1)).all(), "four cells")
    a, b, c, d = hit.astype(int).T
    return dict(placement=a-c, placement_wrong=b-d, question=a-b, question_moved=c-d,
                interaction=(a-c)-(b-d))


def factorial(p, y, group):
    hit = p == y[:, None]
    effects = contrasts(hit)
    return dict(correct=hit.sum(0).tolist(), ties=(p == 0).sum(0).tolist(),
                **{k: interval(v, group) for k, v in effects.items()})


def decision(panels, primary):
    gate = primary["L"]["interaction"]["lower_positive"]
    direct = panels["all"]["L_D"]["net"] > 0
    return dict(positive_interaction=gate, beats_direct=direct,
                explicit_matches_or_better=panels["all"]["E_L"]["net"] >= 0,
                keep_hypothesis=gate and direct)
