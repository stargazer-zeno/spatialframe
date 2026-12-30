"""MQ163 order-consistency and source-bias controls for mq163_lock.

Inputs are aligned per-order margins and public tool choices. Return votes,
control masks and counts. Never accepts targets or reference wrist matches.
"""
import numpy as np
from mq77_policy import require, sign

SEED = 20261230
MAIN = ("U", "B")
CONTROLS = ("weak", "random", "strong")
METHODS = ("P", "X", "D", "C", "first", "second", "mean", *MAIN) + tuple(
    u+"_"+k for u in MAIN for k in CONTROLS)


def offsets(raw, group, held):
    """Estimate preference for B vs A in direct completions from the source only."""
    require(raw.ndim == 3 and raw.shape == (len(group), 2, 2)
            and np.isfinite(raw).all(), "source margins")
    bias = (raw[:, :, 0]-raw[:, :, 1])/2
    if not held:
        return np.median(bias, axis=0)
    require(len(set(group)) > 1, "source groups")
    result = np.empty_like(bias, dtype=float)
    for g in np.unique(group):
        result[group == g] = np.median(bias[group != g], axis=0)
    return result


def debias(raw, bias):
    require(raw.ndim == 2 and raw.shape[1] == 2 and
            np.shape(bias) in ((), (len(raw),)), "offset shape")
    return raw-np.asarray(bias)[..., None]*[1., -1.]


def select(active, number, cost):
    pos = np.flatnonzero(active)
    require(0 <= number <= len(pos) and np.isfinite(cost[pos]).all(), "quota")
    ix = pos[np.argsort(cost[pos], kind="stable")[:number]]
    mask = np.zeros_like(active)
    mask[ix] = True
    return mask


def decide(p, active, x, direct, marked, bias, stream):
    n = len(p)
    require(p.shape == x.shape == active.shape == (n,) and active.dtype == bool
            and marked.shape == direct.shape == (n, 2)
            and np.isin(p, (-1, 1)).all() and np.isin(x, (-1, 0, 1)).all(), "votes")
    require(np.array_equal(sign(marked.mean(1))[active], x[active]), "marked mean")
    stable = (sign(marked) == -p[:, None]).all(1)
    pool = active & (x*p == -1) & stable
    c = np.where(pool, x, p)
    d = sign(direct.mean(1))
    adjusted = debias(direct, bias)
    raw = sign(direct)
    ok = raw == p[:, None]
    allow = dict(first=ok[:, 0], second=ok[:, 1], mean=d == p, U=ok.all(1),
                 B=(sign(adjusted) == p[:, None]).all(1))
    answers = dict(P=p, X=x, C=c, D=d)
    for k, v in allow.items():
        answers[k] = np.where(pool & v, p, c)
    priority = dict(weak=abs(marked.mean(1)), strong=-direct.mean(1)*p)
    for j, name in enumerate(MAIN):
        number = int(sum(pool & allow[name]))
        rng = np.random.default_rng([SEED, stream, j])
        for k, val in dict(**priority, random=rng.random(n)).items():
            ix = select(pool, number, val)
            answers[name+"_"+k] = np.where(ix, p, c)
    require(set(answers) == set(METHODS), "policy names")
    return answers, pool, adjusted


def preference(raw):
    """AA/BB retain a letter. AB/BA retain an anatomical side."""
    z = sign(raw)
    a = z[:, 0]
    b = -z[:, 1]
    return dict(AA=int(sum((a < 0) & (b < 0))), BB=int(sum((a > 0) & (b > 0))),
                AB=int(sum((a < 0) & (b > 0))), BA=int(sum((a > 0) & (b < 0))),
                tie=int(sum(a*b == 0)))


def cost(n, single, active, conflicts):
    """Number of image/prompt inputs implied by the frozen decisions."""
    require(0 <= conflicts <= active <= n-single <= n, "invalid support")
    common = 2*(n-single)
    calls = dict(P=common-2*active, X=common, C=common, D=2*n,
                 first=common+conflicts, second=common+conflicts, mean=common+2*conflicts)
    for name in MAIN:
        calls[name] = calls["mean"]
        for k in CONTROLS:
            calls[name+"_"+k] = calls["mean"] if k == "strong" else common
    return calls
