"""Ordered signed measurements for MQ167, called by lock, fit and scoring.

Only a matrix of body-relative signs and optional training labels enter learning.
The first available column in the learned order wins. No textual input here.
"""
from functools import lru_cache
import numpy as np
from mq72_observe import FIELDS
from mq72_agent import CUT
from mq77_policy import require

NAMES = ("camera",) + FIELDS
STRATA = (("geometry", "hand"), ("geometry", "foot"), ("geometry", "leg"),
          ("depth", "foot"), ("depth", "leg"))
SEED, REPS = 20261230, 10000


def geometric(obs):
    """Convert anatomical [left, right] observations into strict votes."""
    a = np.asarray(obs, dtype=float)
    require(a.shape == (2, len(FIELDS)), "two body sides")
    finite = np.isfinite(a).all(0)
    delta = np.subtract(a[1], a[0], where=finite, out=np.zeros(len(FIELDS)))
    keep = finite & (abs(delta) >= [CUT.get(name, .035) for name in FIELDS])
    return np.where(keep, np.sign(delta), 0).astype(int)


def strata(d):
    for path, part in STRATA:
        rows = (d["kind"] == path) & (d["part"] == part)
        cols = np.arange(int(path == "geometry"), len(NAMES))
        yield path+"_"+part, rows, cols


def solve(x, y):
    """Optimal training hits and priority list. Break ties by column, then +."""
    n, k = x.shape
    require(n > 0 and 0 < k <= 8 and y.shape == (n,) and np.isin(y, (-1, 1)).all()
            and np.isin(x, (-1, 0, 1)).all(), "signed training rows")
    present = (x != 0) @ (1 << np.arange(k))
    agree = x * y[:, None]

    @lru_cache(None)
    def best(mask):
        if mask == (1 << k)-1:
            return 0, ()
        left = (present & mask) == 0
        score, rules = -1, ()
        for j in range(k):
            if mask & (1 << j):
                continue
            tail, rest = best(mask | (1 << j))
            vals = agree[left, j]
            for direction in (1, -1):
                total = tail + int(np.count_nonzero(vals == direction))
                if total > score:
                    score, rules = total, ((j, direction),) + rest
        return score, rules

    return best(0)


def apply(x, rules):
    """Return first available column, sign and decision, with -1/0/0 for missing."""
    n, k = x.shape
    require(sorted(j for j, _ in rules) == list(range(k)) and
            all(s in (1, -1) for _, s in rules) and np.isin(x, (-1, 0, 1)).all(), "priority list")
    out = np.zeros((n, 3), int)
    out[:, 0] = -1
    for j, s in rules:
        active = (out[:, 0] < 0) & (x[:, j] != 0)
        out[active, 0] = j
        out[active, 1] = s
        out[active, 2] = s*x[active, j]
    return out


def partition(data, f):
    """Return exact train/test rows, checking all exclusion keys."""
    split = data["fold"]
    live = data["active"]
    require(f in range(4) and live.dtype == bool and set(split) == set(range(4)), "folds")
    tr = np.flatnonzero(live & (split != f))
    te = np.flatnonzero(live & (split == f))
    for key in ("sha", "group", "prompt", "source"):
        a = data[key]
        require(set(a[tr]).isdisjoint(a[split == f]), key+" spans folds")
    return tr, te
