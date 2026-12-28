"""Exact uniform review allocations for mq117_score.

Inputs are frozen part quotas and arrays of changes from V to direct answers.
All three models use the same subset. Counts are exact integers.
"""
from collections import Counter
from math import comb

import numpy as np

from mq77_policy import require
from mq114_score import draw


def merge(a, b):
    out = Counter()
    for x, i in a.items():
        for y, j in b.items():
            out[tuple(u+v for u, v in zip(x, y, strict=True))] += i*j
    return out


def paired_counts(changes, k):
    """Group equal per-row changes before choosing any of their positions."""
    ways = Counter({(0, 0, 0): 1})
    for (da, db), size in Counter(map(tuple, changes.tolist())).items():
        new = Counter()
        for (used, a, b), n in ways.items():
            for take in range(min(k-used, size)+1):
                new[used+take, a+take*da, b+take*db] += n*comb(size, take)
        ways = new
    return Counter({(a, b): n for (used, a, b), n in ways.items() if used == k})


def summarize(mass, observed):
    n = sum(mass.values())
    mean = sum(a*f for (a,), f in mass.items())/n
    actual = {}
    for key, value in observed.items():
        require(mass[value,] > 0, "not a possible allocation")
        actual[key] = dict(net=value, above_mean=round(value-mean, 6),
                           tail_ge=round(sum(f for (s,), f in mass.items() if s >= value)/n, 8))
    return dict(mean=round(mean, 6), observed=actual, counts={str(a): f for (a,), f in mass.items()})


def exact(delta, pools, selected):
    """The last row of delta is the reduction in joint failures."""
    require(delta.shape[0] == 4 and np.isin(delta, (-1, 0, 1)).all(), "changes")
    change = np.column_stack((delta[:3].sum(0), delta[3]))
    combined = Counter({(0, 0): 1})
    fields = ("q4", "q8", "iv", "fewer_joint")
    masses = {k: Counter({(0,): 1}) for k in fields}
    total = 1
    covered = np.zeros(delta.shape[1], bool)
    for ix, k in pools:
        require(len(set(ix)) == len(ix) and not covered[ix].any(), "overlap")
        covered[ix] = True
        require(all(int(sum(use[ix])) == k for use in selected.values()), "wrong quota")
        total *= comb(len(ix), k)
        combined = merge(combined, paired_counts(change[ix], k))
        for name, row in zip(fields, delta, strict=True):
            term = Counter({(v,): n for v, n in draw(row[ix], k).items()})
            masses[name] = merge(masses[name], term)
    require(all(not use[~covered].any() for use in selected.values()), "outside pool")
    require(sum(combined.values()) == total and all(sum(c.values()) == total for c in masses.values()),
            "random mass")
    out = {}
    for name, row in zip(fields, delta, strict=True):
        out[name] = summarize(masses[name], {k: int(sum(row[use])) for k, use in selected.items()})
    observed = {}
    for arm, mask in selected.items():
        a, b = map(int, change[mask].sum(0))
        require(combined[a, b] > 0, "unattainable joint result")
        observed[arm] = dict(correct_sum=a, fewer_joint=b,
                             weakly_dominating=sum(n for (i, j), n in combined.items() if i >= a and j >= b))
    out["joint"] = dict(observed=observed, counts={f"{a},{b}": n for (a, b), n in combined.items()})
    out["assignments"] = total
    return out
