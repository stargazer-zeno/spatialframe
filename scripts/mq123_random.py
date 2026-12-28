"""Exact MQ123 matched-quota control used in scoring and synthetic tests.

Each set of selected questions applies to all three backbones. Count the joint
distribution of summed hits and at-least-one-hit, plus per-backbone marginals.
"""
from collections import Counter
from math import comb

import numpy as np
from mq77_policy import require
from mq118_score import assignment
from mq123_inputs import PARTS
from mq123_frozen import NAMES, request_masks


def pair_counts(x, y, k):
    """0/1 subset dynamic program with integer multiplicities."""
    require(len(x) == len(y) and 0 <= k <= len(x), "quota")
    levels = [Counter() for _ in range(k+1)]
    levels[0][0, 0] = 1
    for i, (a, b) in enumerate(zip(x, y, strict=True)):
        for j in range(min(i+1, k), 0, -1):
            for (u, v), count in levels[j-1].items():
                levels[j][u+int(a), v+int(b)] += count
    require(sum(levels[k].values()) == comb(len(x), k), "mass")
    return levels[k]


def joint(changes, groups, chosen):
    x, y = changes.sum(1), changes.max(1)
    # S is unanimous on every eligible row. Any-hit change is therefore max(delta).
    mass = Counter({(0, 0): 1})
    total = 1
    for ix, k in groups:
        require(sum(chosen[ix]) == k, "arm quota")
        local = pair_counts(x[ix], y[ix], k)
        merged = Counter()
        for (a, b), n in local.items():
            for (u, v), m in mass.items():
                merged[a+u, b+v] += m*n
        mass = merged
        total *= comb(len(ix), k)
    a, b = int(x[chosen].sum()), int(y[chosen].sum())
    require(sum(mass.values()) == total and mass[a, b] > 0, "support")
    def share(predicate):
        return round(sum(n for (s, t), n in mass.items() if predicate(s, t))/total, 9)
    return dict(assignments=str(total), actual=[a, b],
                mean=[round(sum(key[j]*n for key, n in mass.items())/total, 6) for j in (0, 1)],
                tail_sum=share(lambda s, t: s >= a), tail_both=share(lambda s, t: s >= a and t >= b),
                strictly_better_both=share(lambda s, t: s > a and t > b),
                maintain_sum_reduce_failures=share(lambda s, t: s >= 0 and t > 0))


def control(d, y):
    take = request_masks(d["state"])
    groups = []
    expected = np.zeros(3)
    for part in PARTS:
        ix = np.flatnonzero(take["D85"] & (d["part"] == part))
        quota = int(sum(take["P"][ix]))
        groups.append((ix, quota))
        expected += d["extra"][ix].mean(0)*quota
    old, new = (d[k] == y[:, None] for k in ("S", "D85"))
    diff = new.astype(int) - old.astype(int)
    any_hit = new.any(1).astype(int)-old.any(1)
    require((old[take["D85"]].all(1) == old[take["D85"]].any(1)).all(), "shared answer")
    np.testing.assert_array_equal(any_hit, diff.max(1))
    metrics = np.column_stack([diff, any_hit])
    results = {key: assignment(metrics[:, j], groups, take["P"])
               for j, key in enumerate(NAMES+("fewer_failed",))}
    return dict(marginal=results, joint=joint(diff, groups, take["P"]),
                extra_tokens=np.round(expected, 3).tolist())
