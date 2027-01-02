"""Aggregate frozen MQ175 choices. Called only by mq175_score after sealing.

All rates refer to questions. Round totals represent all allocations for the
same question, so collapse over rounds before resampling entire linked groups.
"""
from collections import Counter
import numpy as np
from mq77_policy import require
from mq175_policy import majority, comparisons, SEED

REPS = 10000


def grouped(delta, groups, rounds):
    require(delta.ndim == 1 and delta.shape == groups.shape and len(delta) > 0 and
            rounds > 0 and np.issubdtype(delta.dtype, np.integer) and
            np.all(abs(delta) <= rounds), "paired totals")
    _, idx = np.unique(groups, return_inverse=True)
    size = np.bincount(idx)
    change = np.bincount(idx, weights=delta).astype(int)
    active = change[change != 0]
    mass = {0: 1}
    for weight in active.tolist():
        other = Counter()
        for total, count in mass.items():
            other[total + weight] += count
            other[total - weight] += count
        mass = other
    denom = 2**len(active)
    require(sum(mass.values()) == denom, "sign distribution")
    p = sum(n for d, n in mass.items() if abs(d) >= abs(int(change.sum())))/denom
    gen = np.random.default_rng(SEED)
    draws = []
    for _ in range(REPS//250):
        ix = gen.integers(len(size), size=(250, len(size)))
        draws.extend(100*change[ix].sum(1)/(rounds*size[ix].sum(1)))
    return dict(groups=len(size), active=len(active), p=p,
                interval_pp=np.percentile(draws, [2.5, 97.5]).tolist(),
                delta_pp=100*int(change.sum())/(rounds*len(delta)))


def outcome(v, y):
    require(v.ndim == 3 and v.shape[0] == len(y) and y.ndim == 1 and
            np.isin(y, [-1, 1]).all(), "answers")
    m = majority(v)
    hit = v == y[:, None, None]
    miss = ~hit.any(2)
    return dict(majority=m == y[:, None], missed=miss, wrong=miss & (v != 0).all(2),
                undecided=m == 0, hit=hit, empty=v == 0)


def summary(t, ref):
    hit = t["majority"]
    return dict(rounds=hit.shape[1], **{k: int(t[k].sum()) for k in
                ("majority", "missed", "wrong", "undecided")},
                correct=t["hit"].sum((0, 1)).tolist(), abstain=t["empty"].sum((0, 1)).tolist(),
                fixed=int((hit & ~ref["majority"]).sum()),
                harmed=int((~hit & ref["majority"]).sum()))


def moves(left, right):
    """Count per-round and per-question changes separately."""
    delta = left.astype(int)-right
    net = delta.sum(1)
    return dict(net=int(net.sum()), increases=int((delta > 0).sum()), decreases=int((delta < 0).sum()),
                questions_up=int((net > 0).sum()), questions_down=int((net < 0).sum()))


def contrasts(t, groups):
    out = {}
    for a, b in comparisons():
        u, v = t[a], t[b]
        for k in ("hit", "empty"):
            require(np.array_equal(u[k].sum(1), v[k].sum(1)), "marginal change")
        rec = {k: moves(u[k], v[k]) for k in ("majority", "missed", "wrong", "undecided")}
        rec["vs"] = b
        for k in ("majority", "missed"):
            rec[k].update(grouped(u[k].sum(1)-v[k].sum(1), groups, u[k].shape[1]))
        out[a] = rec
    return out


def slices(x):
    a, marked, kind = x["active"], x["paired"], x["kind"]
    s = dict(eligible=a, marked=a & marked, direct=a & ~marked, prior_pair=a & x["restored"],
             never_restored=a & ~marked & ~x["restored"], unchanged=~a,
             paid_restored=kind == "restored")
    for k in ("hand", "foot", "leg"):
        s[k] = a & (x["part"] == k)
    for k in ("geometry", "single", "depth", "projection", "local", "supplement"):
        s[k] = kind == k
    return s


def stratify(x, t):
    rows = {}
    for scope, mask in slices(x).items():
        ref = t["Full"]["majority"][mask]
        record = dict(n=int(mask.sum()), groups=len(set(x["group"][mask])),
                      base=int(ref.sum()), comparisons={})
        for a, b in comparisons():
            def values(name):
                m = t[name]["majority"][mask]
                return [int(m.sum()), int((m & ~ref).sum()), int((~m & ref).sum()),
                        *(int(t[name][k][mask].sum()) for k in ("missed", "wrong", "undecided"))]
            record["comparisons"][a] = [values(a), values(b)]
        rows[scope] = record
    return rows


def effects(x, ans, y):
    t = {k: outcome(v, y) for k, v in ans.items()}
    reference = t["Full"]
    history = {}
    for key in ("raw_X", "raw_L", "raw_D"):
        before, after = t[key]["missed"][:, 0], reference["missed"][:, 0]
        harm, fix = ~before & after, before & ~after
        history[key] = dict(fixed=int(fix.sum()), harmed=int(harm.sum()),
                            by_kind=dict(Counter(x["kind"][harm])))
    require(history["raw_X"]["fixed"] == 20 and history["raw_X"]["harmed"] == 36, "history")
    return dict(totals={k: summary(v, reference) for k, v in t.items()}, historical=history,
                contrasts=contrasts(t, x["group"]), strata=stratify(x, t),
                strata_columns=["majority", "fixed", "harmed", "missed", "wrong", "undecided"],
                primary="X_stagger2", seed=SEED, replicates=REPS,
                order="left then right, round totals")
