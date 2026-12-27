"""Finite-horizon tool controller for MQ69. Called by mq69_fit and mq69_replay.

One ring observation is free of extra decisions. A swap costs one image, then
an optional direct check costs two. The policy only receives paid observations.
"""
import numpy as np

from mq16_fit import require
from mq25_score import sign

SEEDS = (20261227, 20261228, 20261229)
LEARNED = ("O", "K", "J", "W", "Y")
BUDGETED = LEARNED + ("L", "C", "R", "Z")
ARMS = BUDGETED + ("A", "F", "D")
DIMS = (4, 6, 5)


def budgets(n):
    return n//2, n//8


def rank(v, count, tie):
    require(0 <= count <= len(v) == len(tie) and np.isfinite(v).all(), "ranking")
    return np.lexsort((tie, -v))[:count]


def magnitude(x):
    return np.tanh(abs(x)/3.)


def first(u, j):
    a = magnitude(u)
    return np.column_stack([a, a*a, j, a*j])


def swapped(u, v):
    return np.column_stack([magnitude(u), magnitude(v), magnitude((u+v)/2),
                            magnitude((u-v)/2), u*v < 0, abs(u) < abs(v)])


def final(m, raw):
    d = raw.mean(1)
    return np.column_stack([np.ones(len(m)), magnitude(m), magnitude(d),
                            magnitude((raw[:, 0]-raw[:, 1])/2), raw.prod(1) < 0])


def logits(z):
    return 1/(1+np.exp(-np.clip(z, -40, 40)))


def soft(z):
    v = np.exp(z-z.max())
    return v/v.sum()


def teacher(u, v, h, raw, ref, y, anchored):
    # Source training oracle only. The direct route supplies no localization claim.
    require(np.isin([h, ref, y], [-1, 1]).all(), "invalid teacher orientation")
    good = h == ref if anchored else np.ones(len(h), bool)
    f = ((sign(u)*h == y) & good).astype(float)
    s = ((sign((u+v)/2)*h == y) & good).astype(float)
    r = (sign(raw.mean(1)) == y).astype(float)
    return ((np.maximum(s, r-.10)-f-.05)/.25, (r-s-.10)/.25, (r-s)/.25)


def trajectory(weights, data, j, arm, rng, fixed=None):
    # A training-only teacher may inspect counterfactual branches. The student
    # only receives first(), then swapped() on chosen rows, then final().
    h = data["h"]
    n = len(h)
    a, b = budgets(n)
    index = np.arange(n)
    u, v = (data["screen"][index, k] for k in (j, 1-j))
    raw = data["direct"]
    t1, t2, t3 = teacher(u, v, h, raw, data["ref"], data["y"], arm != "Y")
    def sample(w, oracle, count):
        scores = w if arm in ("O", "Y") else np.zeros_like(w) if arm == "W" else oracle
        return rank(scores+rng.gumbel(size=len(w)), count, np.arange(len(w)))

    x1 = first(u, j)
    s1 = x1 @ weights[0]
    swap = sample(s1, t1, a) if fixed is None else fixed[0]
    x2 = swapped(u[swap], v[swap])
    s2 = x2 @ weights[1]
    local = sample(s2, t2[swap], b) if fixed is None else fixed[1]
    direct = swap[local]
    m = (u[direct]+v[direct])/2
    x3 = final(m, raw[direct])
    s3 = x3 @ weights[2]
    discord = sign(m)*h[direct] != sign(raw[direct].mean(1))
    take = logits(s3) > rng.random(b)
    g1 = x1.T @ (soft(s1)-soft(t1))
    g2 = x2.T @ (soft(s2)-soft(t2[swap]))
    g3 = x3.T @ ((logits(s3)-logits(t3[direct]))*discord)/max(1, int(sum(discord)))
    return (g1, g2, g3), (swap, local), (swap, direct, take & discord, discord)


def fit(data, arm, seed, steps=96):
    require(arm in LEARNED and len(data["y"]) == 84 and np.isfinite(data["screen"]).all()
            and np.isfinite(data["direct"]).all(), "fit block")
    rng = np.random.default_rng(seed)
    weights = [np.zeros(d) for d in DIMS]
    cache, trace = {}, []
    for i in range(steps):
        view = i % 2
        j = np.full(len(data["y"]), view, int)
        grad, idx, record = trajectory(weights, data, j, arm, rng, cache.get(view))
        if arm == "K":
            cache[view] = idx
        trace.append(record)
        step = .15/np.sqrt(1+i/32)
        weights = [w-step*(g+.01*w) for w, g in zip(weights, grad)]
    return np.concatenate(weights), [np.stack(rows) for rows in zip(*trace)]


class Environment:
    """A metered interface. Future responses are never included in state features."""
    def __init__(self, screen, raw, h, j):
        n = len(h)
        require(screen.shape == raw.shape == (n, 2) and j.shape == (n,)
                and np.isin(h, [-1, 1]).all() and np.isin(j, [0, 1]).all(), "paired bank")
        self._screen, self._raw = screen, raw
        self.h, self.j = h, j
        self.paid = np.zeros((n, 3), bool)

    def call(self, phase, rows):
        require(phase in (0, 1, 2) and rows.ndim == 1 and len(set(rows)) == len(rows)
                and np.isin(rows, np.arange(len(self.h))).all(), "tool indices")
        require(not self.paid[rows, phase].any() and (phase == 0 or self.paid[rows, phase-1].all()),
                "reused or skipped observation")
        self.paid[rows, phase] = True
        v = (self._raw[rows] if phase == 2 else self._screen[rows, self.j[rows] ^ phase])
        require(np.isfinite(v).all(), "unavailable request")
        return v


def act(env, arm, weights):
    require(arm in BUDGETED+("A", "F"), "unknown policy")
    n = len(env.h)
    a, b = budgets(n)
    rng = np.random.default_rng(SEEDS[0])
    t1, t2 = rng.random((2, n))
    w1, w2, w3 = np.split(weights, np.cumsum(DIMS)[:-1])
    u = env.call(0, np.arange(n))
    out = sign(u)*env.h
    if arm in ("R", "Z", "A", "F"):
        a, b = {"F": n, "A": 0}.get(arm, a+2*b), 0
    priority = first(u, env.j) @ w1 if arm in LEARNED else -abs(u)
    ix = rank(t1 if arm == "Z" else priority, a, t1)
    v = env.call(1, ix)
    m = (u[ix]+v)/2
    out[ix] = sign(m)*env.h[ix]
    priority = swapped(u[ix], v) @ w2 if arm in LEARNED else -abs(m)
    loc = rank(priority, b, t2[ix])
    ids = ix[loc]
    raw = env.call(2, ids)
    d = raw.mean(1)
    prefer = (final(m[loc], raw) @ w3 > 0 if arm != "C" else abs(d) > abs(m[loc]))
    use = prefer & (out[ids] != sign(d))
    chosen = ids[use]
    out[chosen] = sign(d[use])
    return out, chosen
