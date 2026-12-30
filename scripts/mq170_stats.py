"""MQ170 diagnostic summaries for mq170_score.

Use fixed marks and a binary error vector to compare inspections at equal budget.
No resampling of labels or refitting of thresholds.
"""
from collections import Counter
from math import comb
import numpy as np
from mq77_policy import require
from mq138_score import holm
from mq170_policy import SEED, BUDGET, PRIMARY, QUOTAS


def swaps(size_delta, gain):
    """Whole-block exchanges conditional on retaining both original quotas."""
    require(sum(size_delta) == 0, "unmatched budget")
    ways = Counter({(0, 0): 1})
    n = 0
    for a, b in zip(size_delta, gain, strict=True):
        if not a and not b:
            continue
        n += 1
        updated = Counter()
        for (x, y), m in ways.items():
            for sign in (-1, 1):
                updated[x+sign*int(a), y+sign*int(b)] += m
        ways = updated
    observed = abs(sum(gain))
    kept = sum(m for (x, y), m in ways.items() if not x)
    tail = sum(m for (x, y), m in ways.items() if not x and abs(y) >= observed)
    return dict(informative=n, configurations=kept, tail=tail, p=tail/kept)


def random_ref(cells, target):
    weights = Counter({0: 1})
    mean = 0.
    for n, e, k in cells:
        n, e, k = int(n), int(e), int(k)
        require(0 <= e <= n and 0 < k <= n, "finite sample")
        mean += k*e/n
        table = Counter()
        for s, w in weights.items():
            for j in range(k+1):
                table[s+j] += w*comb(e, j)*comb(n-e, k-j)
        weights = table
    total = sum(weights.values())
    prob = [weights[i]/total for i in range(max(weights)+1)]
    ci = np.searchsorted(np.cumsum(prob), [.025, .975]).tolist()
    return dict(mean=mean, interval=ci, prob=prob, ge=sum(prob[target:]))


def groups(ids, error, flags, draws=10000):
    _, inv, size = np.unique(ids, return_inverse=True, return_counts=True)
    n = len(size)
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=draws)
    denom = w @ size

    def sums(x):
        return np.bincount(inv, weights=x, minlength=n).astype(int)

    def interval(num, den):
        ok = den > 0
        q = np.percentile(100*num[ok]/den[ok], [2.5, 97.5]).tolist() if ok.any() else None
        return dict(ci=q, empty=int((~ok).sum()))

    risk = {"original": interval(w @ sums(error), denom)}
    contrasts = {}
    for k, mask in flags.items():
        risk[k] = interval(w @ sums(error & ~mask), w @ sums(~mask))
        if k == "joint":
            continue
        a = flags["joint"].astype(int)-mask
        v = sums(a*error)
        loo = v.sum()-v
        r = dict(net=int(v.sum()), pp=100*float(v.sum())/len(error),
                 leave_one=[int(loo.min()), int(loo.max())], **interval(w @ v, denom))
        if k in PRIMARY:
            r.update(swaps(sums(a), v))
        contrasts[k] = r
    for k, adj in zip(PRIMARY, holm([contrasts[m]["p"] for m in PRIMARY]), strict=True):
        contrasts[k]["holm"] = float(adj)
    return dict(n=n, risk=risk, paired=contrasts)


def count(error, flags, scope):
    def size(x):
        return int(np.count_nonzero(x & scope))

    rows = {}
    for k, mask in flags.items():
        both = flags["joint"] & mask
        rows[k] = dict(marked=size(mask), found=size(mask & error), correct=size(mask & ~error),
                       kept=size(~mask), missed=size(~mask & error), overlap=size(both),
                       shared_errors=size(both & error), joint_only=size(~mask & flags["joint"] & error),
                       other_only=size(mask & ~flags["joint"] & error))
    return dict(n=size(scope), errors=size(error), rows=rows)


def passes(found, expected):
    return found["joint"] > max(expected, *(found[k] for k in PRIMARY))


def evaluate(x, flags, error):
    require(error.dtype == bool and error.shape == (64,), "binary errors")
    masks = dict(all=np.ones(len(error), bool), reverse=x["old"]*x["new"] < 0, lost=x["new"] == 0)
    masks.update({p:x["part"] == p for p in QUOTAS})
    masks.update({f"fold{i}":x["fold"] == i for i in range(4)})
    sections = {k:count(error, flags, m) for k, m in masks.items()}
    found = {k:r["found"] for k, r in sections["all"]["rows"].items()}
    uniform = random_ref([(len(error), sum(error), BUDGET)], found["joint"])
    cells = [(sections[k]["n"], sections[k]["errors"], n) for k, n in QUOTAS.items()]
    return dict(sections=sections, uniform=uniform, by_part=random_ref(cells, found["joint"]),
                seed=SEED, draws=10000, gate=passes(found, uniform["mean"]),
                **{k:groups(x[k], error, flags) for k in ("source", "group")})
