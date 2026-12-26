"""Cluster and exact-prompt statistics for mq30_score on frozen margins.

Do not use the matching, ranks or thresholds here for training.
"""
from math import comb
from collections import defaultdict
import numpy as np

from mq16_fit import require
from mq16_score import Cluster
from mq25_score import sign


def match(q, y, sources):
    """Mask repeated sources. Keep the original MQ16 ordering within each side."""
    groups = defaultdict(lambda: [[], []])
    for i, (t, label) in enumerate(zip(q, y)):
        groups[t][int(label > 0)].append(i)
    fixed, all_pairs = [], []
    for left, right in groups.values():
        fixed.extend((l, r) for l, r in zip(left, right) if sources[l] != sources[r])
        pairs = [(l, r) for l in left for r in right if sources[l] != sources[r]]
        if pairs:
            all_pairs.append(np.asarray(pairs, dtype=int))
    return np.array(fixed, dtype=int).reshape(-1, 2), all_pairs


def interval(values):
    usable = values[np.isfinite(values)]
    return np.percentile(100*usable, [2.5, 97.5]).tolist() if len(usable) else None


def tail(won, lost):
    n = won+lost
    return sum(comb(n, i) for i in range(won, n+1))/2**n if n else None


def rank(m, ix):
    left, right = ix.T
    return .5+.5*sign(m[right]-m[left])


def contrast(m, z, y, ix, all_pairs, weights):
    if not len(ix):
        return None
    ordered = rank(m, ix)
    won, lost = int((ordered == 1).sum()), int((ordered == 0).sum())
    hit = sign(m) == y
    return dict(n=len(ix), both=int(hit[ix].all(1).sum()),
                four=int((sign(z)[ix] == y[ix, None]).all(axis=(1, 2)).sum()) if z is not None else None,
                wins=won, losses=lost, ties=len(ix)-won-lost, rank=float(ordered.mean()),
                rank_ci_pct=interval(weights @ ordered/weights.sum(1)), sign_tail=tail(won, lost),
                prompts=len(all_pairs), combinations=sum(map(len, all_pairs)),
                prompt_rank=float(np.mean([rank(m, group).mean() for group in all_pairs])))


def balanced(hit, y):
    return .5*(hit[y < 0].mean(0)+hit[y > 0].mean(0))


def balanced_ci(hit, y, w):
    out = np.zeros(len(w))
    for side in (-1, 1):
        s = y == side
        den = w[:, s].sum(1)
        num = w[:, s] @ hit[s]
        out += .5*np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0)
    return interval(out)


def null_stats(samples, m, y, ix):
    def compare(values, observed):
        return dict(observed=float(observed), mean=float(values.mean()),
                    p05_p95=np.percentile(values, [5, 95]).tolist(), ge=int((values >= observed).sum()))
    values = sign(samples) == y[:, None]
    hit = sign(m) == y
    return dict(correct=compare(values.sum(0), hit.sum()),
                balanced=compare(balanced(values, y), balanced(hit, y)),
                rank=compare(rank(samples, ix).mean(0), rank(m, ix).mean()) if len(ix) else None)


def score(data, arms, q, y, sources, clusters, fold):
    require(set(y) == {-1, 1}, "missing side")
    ix, combinations = match(q, y, sources)
    b = Cluster(clusters)
    w = b.w[:, b.idx]
    pair_weights = None
    if len(ix):
        require(np.all(clusters[ix[:, 0]] == clusters[ix[:, 1]]), "mixed pair")
        p = Cluster(clusters[ix[:, 0]])
        pair_weights = p.w[:, p.idx]
    first = np.sort(np.unique(sources, return_index=True)[1])
    stats, hits = {}, {}
    for key in arms:
        z = data[key]
        two = z.ndim == 2
        m = z.mean(1) if two else z
        hit = sign(m) == y
        hits[key] = hit
        rec = dict(correct=int(hit.sum()), accuracy=float(hit.mean()), balanced=float(balanced(hit, y)),
                   balanced_ci_pct=balanced_ci(hit, y, w), ties=int((sign(m) == 0).sum()),
                   right_prediction=int((sign(m) > 0).sum()),
                   correct_by_side=[int(hit[y == side].sum()) for side in (-1, 1)],
                   correct_by_fold=np.bincount(fold, weights=hit, minlength=4).astype(int).tolist(),
                   unique_correct=int(hit[first].sum()),
                   pairs=contrast(m, z if two else None, y, ix, combinations, pair_weights))
        if two:
            ok = sign(z) == y[:, None]
            rec.update(orders=ok.sum(0).tolist(), both=int(ok.all(1).sum()),
                       changed=int((sign(z[:, 0]) != sign(z[:, 1])).sum()))
        stats[key] = rec
    diffs = {key: b.diff(hits["H"], v) for key, v in hits.items() if key != "H"}
    shuffle = {name: null_stats(data["null"][:, k], data["H"].mean(1), y, ix)
               for k, name in enumerate(("global", "prompt"))}
    primary = stats["H"]
    passed = bool(diffs["native"]["ci_pp"][0] > 0 and primary["balanced_ci_pct"][0] > 50
                  and primary["pairs"] and primary["pairs"]["rank"] > .5)
    return dict(n=len(y), left=int((y < 0).sum()), right=int((y > 0).sum()),
                folds=np.bincount(fold, minlength=4).tolist(), clusters=len(b.sizes),
                unique_n=len(first), arms=stats, H_vs=diffs, shuffles=shuffle, passed=passed)
