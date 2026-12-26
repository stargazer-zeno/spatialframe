"""Net-switch regression, counterfactual controls and full-information fusion.

Called by mq28_fit. Decisions observe only the first path and pose order.
Four-input fusion is a separate control. All quantities are training-local.
"""
import numpy as np

from mq16_fit import require
from mq25_score import sign

DIRECTIONS = ("SB", "AB", "BS", "BA")
PAIRS = ("SB", "SA", "AB")
COLS = {"confidence": (0, 1, 2), "pose": (0, 1, 2, 3),
        "response": (0, 1, 2, 4, 5, 6), "main": tuple(range(7))}
PENALTY = .1


def basic(v):
    require(v.shape == (len(v), 2) and np.isfinite(v).all(), "bad margins")
    m = v.mean(1)
    d = (v[:, 0]-v[:, 1])*.5
    s = sign(v)
    unstable = (s[:, 0] == 0) | (s[:, 0] != s[:, 1])
    return m, d, unstable


def answer(v):
    return sign(basic(v)[0])


def features(v, h, median):
    m, d, unstable = basic(v)
    require(h.shape == m.shape and np.isin(h, [-1, 1]).all(), "unavailable order")
    return np.column_stack((m, abs(m), sign(m), h, abs(d), unstable, abs(d-median)))


def ridge(x, y):
    """Return original-unit slopes and then intercept, fitted on standard scores."""
    n, p = x.shape
    require(n > 1 and y.shape == (n,) and np.isfinite(x).all()
            and np.isfinite(y).all(), "invalid regression inputs")
    center = x.mean(0)
    scale = np.where(x.std(0) > 1e-12, x.std(0), 1.)
    normalized = (x-center)/scale
    slopes = np.linalg.solve(normalized.T @ normalized + PENALTY*n*np.eye(p),
                             normalized.T @ (y-y.mean()))/scale
    return np.append(slopes, y.mean()-center @ slopes)


def infer(x, coef):
    return x @ coef[:-1]+coef[-1]


def train_switch(first, second, h, y):
    """A positive target means the second route alone gives the right answer."""
    delta = (answer(second) == y).astype(float)-(answer(first) == y)
    med = np.median(basic(first)[1])
    z = features(first, h, med)
    return dict(median=med, **{k: ridge(z[:, ids], delta) for k, ids in COLS.items()})


def switch_scores(first, h, fit):
    """No second scores, answer labels, prompt IDs or batch statistics."""
    z = features(first, h, fit["median"])
    return {name: infer(z[:, cols], fit[name]) for name, cols in COLS.items()}


def fusion_design(a, b, medians, extended):
    parts = []
    for v, med in zip((a, b), medians):
        m, d, u = basic(v)
        parts.append(m)
        if extended:
            s = sign(m)
            parts.extend([s*abs(d), s*u, s*abs(d-med)])
    return np.column_stack(parts)


def train_fusion(a, b, y):
    med = np.array([np.median(basic(v)[1]) for v in (a, b)])
    return dict(median=med, plain=ridge(fusion_design(a, b, med, False), y),
                extended=ridge(fusion_design(a, b, med, True), y))


def fuse(a, b, fit):
    return {key: sign(infer(fusion_design(a, b, fit["median"], key == "extended"), fit[key]))
            for key in ("plain", "extended")}


def quotas(counts, budget):
    """Exact largest remainder apportionment. Equal remainders prefer lower fold."""
    sizes = np.array(counts, dtype=int)
    n = int(sizes.sum())
    require(n > 0 and 0 <= budget <= n and min(sizes) >= 0, "review budget")
    q, rem = np.divmod(sizes*budget, n)
    q[np.argsort(-rem, kind="stable")[:budget-int(q.sum())]] += 1
    require(q.sum() == budget and (q <= sizes).all(), "apportionment")
    return q


def top(values, n):
    require(0 <= n <= len(values) and np.isfinite(values).all(), "rank input")
    mask = np.zeros(len(values), bool)
    mask[np.argsort(-values, kind="stable")[:n]] = True
    return mask


def choose(first, h, fit, quota):
    """Single-query masks and separately labelled batch selection controls."""
    confidence = abs(basic(first)[0])
    u = basic(first)[2]
    gains = switch_scores(first, h, fit)
    selected = dict(unstable=u, rare=h > 0, matched_low=top(-confidence, int(u.sum())),
                    fixed_low=top(-confidence, quota))
    selected.update({name: gain > 0 for name, gain in gains.items()})
    selected.update({"fixed_"+name: top(gain, quota) for name, gain in gains.items()})
    return selected, gains
