"""Exact side-count null and paired group intervals used by mq132_score.

Inputs are already frozen hard votes and the scored left/right matching.
All paired observations from a connected component travel together.
"""
from collections import Counter
from math import comb

import numpy as np

from mq77_policy import require
from mq101_audit import SEED, REPS


def distribution(n, right, pairs):
    """Joint counts for disjoint edges. Unpaired slots absorb remaining votes."""
    require(0 <= 2*pairs <= n and 0 <= right <= n, "vote support")
    states = Counter({(0, 0): 1})
    # (number of right votes spent, number of perfectly oriented pairs)
    for _ in range(pairs):
        nxt = Counter()
        for (used, hit), ways in states.items():
            for cost, bonus in ((0, 0), (1, 0), (1, 1), (2, 0)):
                if used+cost <= right:
                    nxt[used+cost, hit+bonus] += ways
        states = nxt
    spare = n-2*pairs
    hist = Counter()
    for (used, hit), ways in states.items():
        if right-used <= spare:
            hist[hit] += ways*comb(spare, right-used)
    require(sum(hist.values()) == comb(n, right), "incomplete distribution")
    return hist


def matched_null(v, prompt, fixed, all_pairs):
    """Condition on full prompt counts, keeping any zero votes at fixed locations."""
    require(len(np.unique(fixed)) == 2*len(fixed), "reused image")
    observed = int(sum((v[fixed[:, 0]] == -1) & (v[fixed[:, 1]] == 1)))
    out, expected, sensitivity = Counter({0: 1}), 0., []
    for edges in all_pairs:
        q = prompt[edges[0, 0]]
        bucket = v[prompt == q]
        n, r = int(np.count_nonzero(bucket)), int(sum(bucket == 1))
        p = r*(n-r)/(n*(n-1)) if n > 1 else 0.
        sensitivity.append(p*float((v[edges] != 0).all(1).mean()))
        ix = fixed[prompt[fixed[:, 0]] == q]
        if not len(ix):
            continue
        k = int((v[ix] != 0).all(1).sum())
        expected += k*p
        step = Counter()
        for b, w in distribution(n, r, k).items():
            for a, t in out.items():
                step[a+b] += t*w
        out = step
    total = sum(out.values())
    mean = sum(a*t for a, t in out.items())/total
    require(abs(mean-expected) < 1e-10 and out[observed] > 0, "mean or support mismatch")
    return dict(observed=observed, mean=round(mean, 6), tail_ge=sum(
        t for a, t in out.items() if a >= observed)/total,
        equal_prompt_expected_pct=round(100*float(np.mean(sensitivity)), 5) if sensitivity else None)


def estimate(values, groups):
    """Return mean, group bootstrap limits and delete-one-group range, in points."""
    v = np.asarray(values, float)
    require(len(v) == len(groups) > 0 and v.ndim == 2, "empty or invalid sample")
    _, inv, size = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros((len(size), v.shape[1]))
    np.add.at(sums, inv, v)
    result = dict(pct=np.round(100*v.mean(0), 4).tolist(), ci95=None, leave_one=None)
    if len(size) == 1:
        return result
    dropped = (sums.sum(0)-sums)/(len(v)-size[:, None])
    result["leave_one"] = np.round(100*np.stack([dropped.min(0), dropped.max(0)], 1), 4).tolist()
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(size), size=(REPS, len(size)))
    boot = sums[draws].sum(1)/size[draws].sum(1)[:, None]
    result["ci95"] = np.round(100*np.percentile(boot, [2.5, 97.5], axis=0).T, 4).tolist()
    return result


def events(v, edges):
    left, right = v[edges[:, 0]], v[edges[:, 1]]
    valid = (left != 0) & (right != 0)
    labels = dict(both=(left == -1) & (right == 1), repeated=valid & (left == right),
                  reversed=(left == 1) & (right == -1), unanswered=~valid)
    require((sum(x.astype(int) for x in labels.values()) == 1).all(), "invalid side")
    return labels


def equal_by_prompt(x, q):
    return np.array([x[q == key].mean(0) for key in np.unique(q)])
