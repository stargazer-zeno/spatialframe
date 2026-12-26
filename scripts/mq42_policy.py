"""Fixed-budget, single-setting screening and selective review for MQ42.

Called by mq42_run and mq42_score. Scores for an additional observation
are not arguments of choose. Batches are kept within the held-out strata.
"""
import numpy as np

from mq16_fit import require
from mq25_score import sign

RULES = ("conflict", "margin", "pressure", "action")


def allocation(groups, eligible, budget):
    require(groups.shape == eligible.shape and eligible.dtype == bool and
            0 <= budget <= eligible.sum() and eligible.any(), "invalid budget")
    levels, counts = np.unique(groups[eligible], return_counts=True)
    floor, rem = np.divmod(counts*budget, counts.sum())
    order = np.lexsort((levels, -rem))
    floor[order[:budget-floor.sum()]] += 1
    require(floor.sum() == budget and (floor <= counts).all(), "allocation")
    return dict(zip(levels.tolist(), floor.tolist()))


def flags(eligible, s, b, lo, hi):
    return (eligible & (sign(s)*sign(b) == -1),
            eligible & (sign(lo) != sign(hi)))


def choose(groups, eligible, s, b, m, lo, hi, budget):
    """Each array has one entry per image for the current version only."""
    require(groups.ndim == 1 and all(v.shape == groups.shape and np.isfinite(v).all()
            for v in (s, b, m, lo, hi)), "single setting required")
    conflict, pressure = flags(eligible, s, b, lo, hi)
    pool = {k: np.zeros(len(m), bool) for k in RULES}
    for g, n in allocation(groups, eligible, budget).items():
        ids = np.flatnonzero(eligible & (groups == g))
        for key, mask in pool.items():
            primary = {"conflict": ~conflict, "pressure": ~pressure}.get(key, np.zeros(len(m), bool))
            secondary = np.abs(b if key == "action" else m)
            order = np.lexsort((ids, secondary[ids], primary[ids]))
            mask[ids[order[:n]]] = True
    require(all(m.sum() == budget and not m[~eligible].any() for m in pool.values()), "coverage")
    return pool


def screen(data, budget):
    out = {k: np.zeros_like(data["m"], dtype=bool) for k in RULES}
    for j in range(4):
        result = choose(data["group"], data["h"] != 0,
                        *(data[k][:, j] for k in ("s", "b", "m", "lo", "hi")), budget)
        for key in RULES:
            out[key][:, j] = result[key]
    return out


def review(m, selected, step):
    """Obtain exactly the opposite color or option score on selected rows."""
    require(m.ndim == 2 and m.shape[1] == 4 and selected.shape == m.shape
            and selected.dtype == bool and step in (1, 2), "invalid review")
    scores = m.astype(float).copy()
    row, cell = np.nonzero(selected)
    scores[row, cell] = (m[row, cell]+m[row, cell ^ step])/2
    return sign(scores).astype(np.int8)
