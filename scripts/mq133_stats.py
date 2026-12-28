"""MQ133 paired contrasts, permutation averages and clustered uncertainty.

Called by mq133_score with outcome cubes [observations, subsets, models].
All four contributions are measured on the same denominator as the full effect.
"""
from itertools import combinations, permutations

import numpy as np

from mq77_policy import require
from mq101_audit import SEED, REPS
from mq133_lock import BITS, NAMES

same = np.testing.assert_array_equal
SWITCHES = "GDSR"


def additions(x):
    """All 24 insertion orders, retaining each observation for common resampling."""
    x = np.asarray(x, dtype=float)
    require(x.ndim == 3 and x.shape[1] == 16, "expected 16 subsets")
    paths = []
    for order in permutations(BITS):
        mask, steps = 0, {}
        for b in order:
            steps[b] = x[:, mask+b]-x[:, mask]
            mask += b
        paths.append(np.stack([steps[b] for b in BITS], axis=1))
    paths = np.asarray(paths)
    mean = paths.mean(0)
    np.testing.assert_allclose(mean.sum(1), x[:, -1]-x[:, 0], atol=1e-12)
    return mean, paths.sum(1)


def nonlinear(x):
    """Count opposing interactions separately, even if their sum is zero."""
    result = {}
    for a, b in combinations(BITS, 2):
        y = x[:, a+b]-x[:, a]-x[:, b]+x[:, 0]
        result[NAMES[a+b]] = dict(positive=(y > 0).sum(0).tolist(),
                                   negative=(y < 0).sum(0).tolist(), net=y.sum(0).tolist())
    return result


def by_prompt(x, prompt, group):
    keys, idx = np.unique(prompt, return_index=True)
    require(len(set(zip(prompt, group))) == len(keys), "prompt crosses components")
    return np.stack([x[prompt == key].mean(0) for key in keys]), group[idx]


def bounds(x, groups, reps=REPS):
    """Percentile limits of all paired differences using the same group draws."""
    require(len(groups) == len(x) > 0 and reps > 0, "empty panel")
    _, inv, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    n = len(sizes)
    if n < 2:
        return None
    sums = np.zeros((n, x.shape[1]*x.shape[2]))
    np.add.at(sums, inv, x.reshape(len(x), -1))
    rng = np.random.default_rng(SEED)
    boot = np.empty((reps, sums.shape[1]))
    for start in range(0, reps, 256):
        m = min(256, reps-start)
        draws = rng.integers(n, size=(m, n))
        weights = np.bincount((draws+n*np.arange(m)[:, None]).ravel(), minlength=m*n).reshape(m, n)
        boot[start:start+m] = (weights @ sums)/(weights @ sizes)[:, None]
    limits = np.percentile(boot*100, [2.5, 97.5], axis=0).T
    return limits.reshape(x.shape[1], x.shape[2], 2).round(4).tolist()


def describe(hit, groups, prompts=None, repeated=None):
    """Raw gains/losses refer to edges, equal-prompt quantities to means of rates."""
    hit = np.asarray(hit, dtype=int)
    require(np.isin(hit, (0, 1)).all() and len(hit) == len(groups) > 0, "binary outcomes")
    is_pair = repeated is not None
    if is_pair:
        repeated = np.asarray(repeated, dtype=int)
        require(repeated.shape == hit.shape and np.isin(repeated, (0, 1)).all()
                and (hit+repeated <= 1).all(), "pair events")
    diff = hit-hit[:, :1]
    weighted, key = (hit, groups) if prompts is None else by_prompt(hit, prompts, groups)
    if is_pair:
        same_answer = repeated if prompts is None else by_prompt(repeated, prompts, groups)[0]
    delta = weighted-weighted[:, :1]
    phi, totals = additions(weighted)
    drop = weighted[:, -1:]-weighted[:, [15-b for b in BITS]]
    stacked = np.concatenate([delta, phi, drop], axis=1)
    ci = bounds(stacked, key)
    out = dict(n=len(hit), units=len(weighted), groups=len(set(key)), arms={}, contributions={})
    for i, name in enumerate(NAMES):
        row = dict(hits=hit[:, i].sum(0).tolist(), gain=(diff[:, i] > 0).sum(0).tolist(),
                   harm=(diff[:, i] < 0).sum(0).tolist(), pct=(100*weighted[:, i].mean(0)).round(4).tolist(),
                   pp=(100*delta[:, i].mean(0)).round(4).tolist(), ci95=ci[i] if ci else None)
        if is_pair:
            row.update(repeated=repeated[:, i].sum(0).tolist(),
                       same_pct=(100*same_answer[:, i].mean(0)).round(4).tolist(),
                       reversed=(1-hit[:, i]-repeated[:, i]).sum(0).tolist())
        out["arms"][name] = row
    for j, bit in enumerate(BITS):
        steps = totals[:, j]*(100/len(weighted))
        out["contributions"][NAMES[bit]] = dict(
            alone_pp=out["arms"][NAMES[bit]]["pp"],
            removal_pp=(100*drop[:, j].mean(0)).round(4).tolist(),
            removal_ci95=ci[20+j] if ci else None,
            avg_pp=(100*phi[:, j].mean(0)).round(4).tolist(),
            avg_ci95=ci[16+j] if ci else None,
            order_range_pp=np.stack([steps.min(0), steps.max(0)], axis=1).round(4).tolist())
    if is_pair:
        out["interactions"] = nonlinear(hit)
    return out
