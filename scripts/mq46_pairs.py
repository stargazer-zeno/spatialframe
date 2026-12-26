"""Same-prompt pair enumeration, scores and interventions for mq46_switch.

Only for analysis after sealing predictions. A row is a training image, not
a new labelled example. Every color/order setting is compared to itself.
"""
from collections import defaultdict
from itertools import combinations
import numpy as np

from mq16_fit import require
from mq25_score import sign
from mq41_score import bootstrap

REFS = ("H", "SA", "BBh")


def pairs(public, idx, y):
    require(len(public) == len(idx) == len(y) and np.isin(y, (-1, 1)).all(), "cohort")
    prompts = defaultdict(list)
    for i, (r, j) in enumerate(zip(public, idx)):
        prompts[j["part"], r["question"], tuple(r["options"])].append(i)
    def eligible(i, j):
        return idx[i]["group"] != idx[j]["group"] and public[i]["sha"] != public[j]["sha"]
    buckets = {"change": [], "keep": [], "fixed": []}
    for k, ids in enumerate(prompts.values()):
        for i, j in combinations(ids, 2):
            if eligible(i, j):
                buckets["keep" if y[i] == y[j] else "change"].append((i, j, k))
        left, right = [[i for i in ids if y[i] == s] for s in (-1, 1)]
        buckets["fixed"].extend((i, j, k) for i, j in zip(left, right) if eligible(i, j))
    return {name: np.asarray(v, int).reshape(-1, 3) for name, v in buckets.items()}


def aggregate(values, prompt):
    """One mean per distinct wording, preserving sorted prompt order."""
    _, g = np.unique(prompt, return_inverse=True)
    return np.bincount(g, weights=values)/np.bincount(g)


def compare(d, cluster):
    """Resample whole connected components, normalizing by prompt count."""
    weights, code = bootstrap(cluster)
    net = np.bincount(code, weights=d)
    diff = (weights @ net)/(weights @ np.bincount(code))
    return dict(pp=100*float(d.mean()), clusters=len(net), wins=int((net > 1e-12).sum()),
                losses=int((net < -1e-12).sum()), ties=int((abs(net) <= 1e-12).sum()),
                ci=(100*np.quantile(diff, [.025, .975])).tolist() if len(net) > 1 else None)


def measure(edges, pred, y, clusters):
    if not len(edges):
        return dict(n=0)
    i, j, q = edges.T
    require(np.array_equal(clusters[i], clusters[j]), "prompt split")
    _, first = np.unique(q, return_index=True)
    groups = clusters[i[first]]
    require(all(len(set(clusters[i[q == k]])) == 1 for k in set(q)), "mixed cluster")
    stats, means = {}, {}
    for name, values in pred.items():
        a, b = values[i], values[j]
        require(a.shape == b.shape == (len(i), 4) and np.isin(values, [-1, 0, 1]).all(), "decisions")
        ok = (a == y[i, None]) & (b == y[j, None])
        wrong = (a == -y[i, None]) & (b == -y[j, None])
        answer = (a != 0) & (b != 0)
        means[name] = aggregate(ok.mean(1), q)
        stats[name] = dict(prompt_both=float(means[name].mean()), both=float(ok.sum()/4),
                           all=int(ok.all(1).sum()), reversed=float(wrong.sum()/4),
                           switch=float(aggregate(((a != b) & answer).mean(1), q).mean()),
                           unresolved=int((~answer).sum()), cells=ok.sum(0).tolist())
    effects = {r: compare(means["M"]-means[r], groups) for r in REFS} if "M" in means else {}
    return dict(n=len(i), images=len(set(i) | set(j)), prompts=len(first), clusters=len(set(groups)),
                methods=stats, M_minus=effects)


def exchange(edges, y, folds, factors):
    """Swap component scores in both directions, with receiver parameters."""
    if not len(edges):
        return dict(n=0)
    s, u, h, w, m = (factors[k] for k in ("s", "u", "h", "w", "M"))
    i, j, q = edges.T
    a, b = np.stack([i, j]), np.stack([j, i])
    require(np.all(h[a] != 0) and np.array_equal(folds[i], folds[j])
            and np.array_equal(w[i], w[j]), "unmatched or missing")
    def evaluate(si, ui, hi):
        v = (s[si][..., [0, 0, 1, 1]]*w[a][..., 0] +
             u[ui][..., [0, 1, 0, 1]]*h[hi][..., None]*w[a][..., 1]+w[a][..., 2])
        return sign(v)
    require(np.array_equal(evaluate(a, a, a), m[a]) and
            np.array_equal(evaluate(b, b, b), m[b]), "factor alignment")
    before = (m[a] == y[a][..., None]).all(0)
    values = {}
    for name, indices in dict(original=(a, a, a), S=(b, a, a), U=(a, b, a),
                              h=(a, a, b), hU=(a, b, b)).items():
        post = evaluate(*indices)
        both = (post == y[a][..., None]).all(0)
        values[name] = dict(both=float(both.sum()/4), prompt_both=float(aggregate(both.mean(1), q).mean()),
                            rescued=float((~before & both).sum()/4), broken=float((before & ~both).sum()/4),
                            changed_answers=float((post != m[a]).sum()/4))
    return dict(n=len(i), prompts=len(set(q)), images=len(set(i) | set(j)),
                slot_change_if_order_correct=int((y[i]*h[i] != y[j]*h[j]).sum()), swap=values)


def study(public, idx, y, clusters, fold, pred, factors=None):
    edges = pairs(public, idx, y)
    results = {k: measure(v, pred, y, clusters) for k, v in edges.items()}
    results["mixed_prompts"] = len(set(edges["change"][:, 2]) & set(edges["keep"][:, 2]))
    if factors is not None:
        h = factors["h"]
        require(np.array_equal(factors["M"], pred["M"]) and np.isin(h, [-1, 0, 1]).all(), "geometry")
        for name, v in edges.items():
            i, j, _ = v.T
            valid = (h[i] != 0) & (h[j] != 0)
            results[name]["missing"] = int((~valid).sum())
            results[name]["by_order"] = {
                k: exchange(v[valid & mask], y, fold, factors)
                for k, mask in (("same", h[i] == h[j]), ("different", h[i] != h[j]))}
    return results, edges


def gate(results):
    for model in results.values():
        for name in ("change", "keep"):
            r = model[name]
            if r.get("clusters", 0) < 2 or set(r["M_minus"]) != set(REFS):
                return False
            for e in r["M_minus"].values():
                if (e["ci"][0] <= 0 if name == "change" else e["pp"] < -1e-10):
                    return False
    return len(results) == 2
