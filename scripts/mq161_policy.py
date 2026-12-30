"""Fixed evidence gates and matched override budgets, called by mq161_lock.

Only consumes observable evidence and frozen model scores. The amount of
unmarked image inference is kept separate from the number of changed answers.
"""
from collections import Counter
import numpy as np

from mq77_policy import require, sign
from mq158_score import SEED


def rank(pool, weight, fold, path, reference=None):
    """Match a fixed count per stratum, or take its floor half. No labels."""
    n = len(pool)
    require(all(a.shape == (n,) for a in (weight, fold, path)) and not np.any(~np.isfinite(weight)),
            "ranking")
    require(reference is None or (reference.shape == (n,) and not (reference & ~pool).any()),
            "reference outside eligible set")
    order = np.random.default_rng(SEED).permutation(n)
    selected, shuffled = np.zeros((2, n), bool)
    probability = np.zeros(n)
    for f, k in sorted(set(zip(fold, path, strict=True))):
        ids = np.flatnonzero(pool & (fold == f) & (path == k))
        if not len(ids):
            continue
        count = len(ids)//2 if reference is None else int(reference[ids].sum())
        chosen = ids[np.lexsort((order[ids], -np.abs(weight[ids])))]
        selected[chosen[:count]] = True
        shuffled[ids[order[ids].argsort()[:count]]] = True
        probability[ids] = count/len(ids)
    require(selected.sum() == shuffled.sum() and
            (reference is None or reference.sum() == selected.sum()), "budget")
    return selected, shuffled, probability


def queries(kind, confirm):
    eligible = kind != "original"
    requests = dict(primary=eligible & (confirm == "opposite"),
                    weak=(kind == "geometry") & (confirm != "same"),
                    direct=kind == "direct", single=kind == "single")
    require(not (requests["primary"] & ~np.isin(kind, ("depth", "geometry"))).any(),
            "unsupported measurement")
    return requests


def act(a, b, n, h, kind, confirm, fold):
    """b,n,h are four-view, native and body scores, respectively."""
    require(all(x.shape == kind.shape for x in (a, b, n, h, confirm, fold)) and
            np.all(abs(a) == 1), "shape")
    four, one, body = map(sign, (b, n, h))
    out = kind != "original"
    pool = out & (a*four == -1)
    request = queries(kind, confirm)
    decisions = {"full": a, "all": np.where(pool, four, a),
                 "native": np.where(out & (one != 0), one, a)}
    rankings = {}

    def add(key, subset, quota):
        by, random, p = rank(pool, b, fold, subset, quota)
        decisions[key+"_rank"] = np.where(by, four, a)
        decisions[key+"_random"] = np.where(random, four, a)
        rankings[key] = p

    for k, q in request.items():
        active = q & pool
        decisions[k] = np.where(active, four, a)
        if k in ("single", "direct"):
            decisions[k+"_native"] = np.where(q & (one != 0), one, a)
            for name, v in (("native", one), ("body", body)):
                decisions[k+"_agree_"+name] = np.where(active & (v == four), four, a)
        add(k+"_path", kind, active)
        add(k+"_fold", np.zeros(len(kind), int), active)
    add("half", kind, None)
    for pred in decisions.values():
        require(np.array_equal(pred[~out], a[~out]) and np.all(abs(pred) == 1), "invalid action")
    return decisions, rankings


def inventory(d):
    def frequency(x):
        return dict(Counter(x.tolist()))
    kind = d["kind"]
    orig, g = kind == "original", kind == "geometry"
    gates = queries(kind, d["confirm"])
    gates["all"] = ~orig
    costs = {}
    for k, v in gates.items():
        count = int(v.sum())
        costs[k] = dict(requests=count, extra=4*count, total=574+4*count,
                        native_total=574+count, skip_direct=2*int((v & (kind == "direct")).sum()))
    return dict(routes=frequency(kind), confirm=frequency(d["confirm"]),
                depth=frequency(d["depth"]), calls=costs,
                by_route={k: frequency(d["confirm"][kind == k]) for k in sorted(set(kind.tolist()))},
                markers=frequency(d["match"][orig]),
                geometry={k: frequency(d[k][g]) for k in ("confirm", "loose", "question")},
                geometry_cost={"images": int(g.sum()), "categories": int(d["categories"][g].sum()),
                               "crops": int(d["crops"][g].sum())},
                marker_cost={"images": int(orig.sum()), "categories": int(d["categories"][orig].sum()),
                             "crops": int(d["crops"][orig].sum())})
