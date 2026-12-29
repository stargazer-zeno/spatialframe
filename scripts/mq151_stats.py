"""Aggregate mq151_run predictions. References enter only for training-side audit.

Report original denominators, error strata, upper bounds and paired intervals.
"""
from collections import Counter

import numpy as np

from mq77_policy import require
from mq138_policy import DROPS
from mq151_rank import available, options, budget

SEED = 20261229


def contrast(hit, prior, groups):
    d = np.asarray(hit, int)-np.asarray(prior, int)
    _, ix = np.unique(groups, return_inverse=True)
    ix = ix.reshape(-1)
    n = int(ix.max())+1
    sums, counts = np.bincount(ix, weights=d), np.bincount(ix)
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(40):
        take = rng.integers(n, size=(250, n))
        values.append(100*sums[take].sum(1)/counts[take].sum(1))
    return dict(gain=int(sum(d > 0)), harm=int(sum(d < 0)), net=int(d.sum()),
                groups_up=int(sum(sums > 0)), groups_down=int(sum(sums < 0)),
                pp=round(100*d.mean(), 4),
                ci=np.round(np.percentile(np.concatenate(values), (2.5, 97.5)), 4).tolist())


def hit(ref, action, fallback=0):
    j, slot = action
    good = j is not None and ref["overlap"][j] >= .5
    hand = (slot or fallback) in ref["valid"]
    return good, hand, good and hand


def separate(x, r):
    idx, _ = x["base"]
    if idx is None:
        return "no_detection"
    if r["overlap"][idx] >= .5:
        return "target"
    if max(r["overlap"]) >= .5:
        return "alternative"
    return "partial" if max(r["overlap"]) > 0 else "disjoint"


def describe(items, refs):
    where = Counter(separate(x, r) for x, r in zip(items, refs))
    where["missing"] = len(refs)-len(items)
    groups = {}
    for x, r in zip(items, refs):
        same = options(x, "same")
        good = [j for j, s in same if j is not None and r["overlap"][j] >= .5]
        bad = [j for j, s in same if j is not None and r["overlap"][j] < .5]
        p = x["base"][0]
        flags = dict(multiple=len(same) > 1, informative=bool(good and bad),
                     usable=bool(good and bad and available(x)),
                     other_in_pool=any(r["alt"]), chosen_other=p is not None and r["alt"][p],
                     different_cluster=bool(good and any(r["alt"][j] for j in bad)),
                     can_learn=available(x))
        for k, flag in flags.items():
            groups.setdefault(k, [])
            if flag:
                groups[k].append(r["group"])
    return dict(strata=dict(where), support={k: [len(v), len(set(v))] for k, v in groups.items()})


def panel(items, refs, decisions, model=0, pairs=None, clean=False):
    require(len(items) == len(decisions), "prediction coverage")
    n = len(refs)
    ix = np.array([r.get("clean", True) or not clean for r in refs])
    group = np.array([v["group"] for v in refs])
    keys = "AWTSHJFR"
    acc = {k: np.zeros((n, 3), bool) for k in keys}
    ceiling = {k: np.zeros(n, bool) for k in ("same", "auto", "all", "eligible")}
    for i, (x, ans) in enumerate(zip(items, decisions)):
        r = refs[i]
        fallback = x.get("fallback", [0])[model]
        require(ans["A"] == x["base"] and ans["W"] == x["w5"], "fixed actions")
        for k in keys:
            action = ans[k]
            if k in "SHJFR":
                require(tuple(action) in options(x, {"S": "same", "R": "fixed"}.get(k, "all"))
                        and (available(x) or action == ans["A"]), "legal move")
            acc[k][i] = hit(r, action, fallback)
        for k in ("same", "auto", "all"):
            ceiling[k][i] = any(hit(r, a, fallback)[2] for a in options(x, k))
        ceiling["eligible"][i] = ceiling["all"][i] if available(x) else acc["A"][i, 2]
    require(np.all(ceiling["same"] <= ceiling["auto"]) and np.all(ceiling["auto"] <= ceiling["all"]),
            "nested bounds")
    require(all(np.all(acc[k][:, 2] <= ceiling["eligible"]) for k in "SJHFR"), "upper bound")
    base = acc["A"][:, 2]
    out = dict(n=int(sum(ix)), groups=len(set(group[ix])), arms={}, ceiling={}, comparisons={})
    for k, scores in acc.items():
        d = scores[ix, 2].astype(int)-base[ix].astype(int)
        out["arms"][k] = dict(hits=scores[ix].sum(0).tolist(), gain=int(sum(d > 0)), harm=int(sum(d < 0)))
    for k, c in ceiling.items():
        out["ceiling"][k] = int(c[ix].sum())
    for k in ("A", "W", "J", "R"):
        out["comparisons"][k] = contrast(acc["F"][ix, 2], acc[k][ix, 2], group[ix])
    o, h, _ = acc["A"].T
    out["baseline"] = dict(object_only=int(sum(ix & o & ~h)), hand_only=int(sum(ix & h & ~o)),
                           neither=int(sum(ix & ~o & ~h)))
    if pairs is not None:
        a, b = np.asarray(pairs).T
        require(sorted(a.tolist()+b.tolist()) == list(range(n)) and np.all(group[a] == group[b]), "pairs")
        paired = {k: z[a, 2] & z[b, 2] for k, z in acc.items()}
        out["paired"] = dict(n=len(a), hits={k: int(v.sum()) for k, v in paired.items()},
                             ceiling={k: int(sum(c[a] & c[b])) for k, c in ceiling.items()},
                             comparisons={k: contrast(paired["F"], paired[k], group[a]) for k in "AW"})
    return out


def mirror(z, routes, y, pred):
    """Counterfactual availability, not causal attribution of an incorrect answer."""
    keys = [k[5:] for k in z if k.startswith("cost_")]
    h = {k: z[k] == y[:, None] for k in keys}
    fits = {k: budget(z, k) for k in keys}
    kinds = np.array([r["kind"] for r in routes])
    base = h["Full"]
    any_hit = np.logical_or.reduce(list(h.values()))
    affordable = np.logical_or.reduce([h[k] & fits[k] for k in keys])
    require(np.all(affordable >= base) and np.all(any_hit >= affordable), "upper bound")
    slices = {}
    for key, a in (("kind", kinds), ("part", z["part"])):
        slices[key] = {}
        for v in sorted(set(a)):
            f = a == v
            slices[key][str(v)] = dict(n=int(sum(f)), correct=base[f].sum(0).tolist(),
                                        budget=affordable[f].sum(0).tolist(), free=any_hit[f].sum(0).tolist())
    ablate = np.logical_or.reduce([h[k] for k in DROPS])
    views = np.logical_or.reduce([h[k] for k in ("D", "X", "L")])
    detail = {}
    for name, mask in (("drop_only", ablate & ~views), ("views_only", ~ablate & views),
                       ("both", ablate & views), ("other_only", ~ablate & ~views & any_hit),
                       ("unresolved", ~any_hit)):
        detail[name] = ((~base) & mask).sum(0).tolist()
    out = dict(n=len(y), groups=len(set(z["group"])), correct=base.sum(0).tolist(),
               budget=affordable.sum(0).tolist(), free=any_hit.sum(0).tolist(), strata=slices,
               recoverable=detail)
    for k, use in pred.items():
        require((~use | (fits["D"] & (kinds == "original")[:, None])).all(), "fallback cost")
        scores = np.where(use, h["D"], base)
        out[k] = dict(changed_route=use.sum(0).tolist(), correct=scores.sum(0).tolist(),
                      delta=[contrast(v, u, z["group"]) for v, u in zip(scores.T, base.T)])
    return out
