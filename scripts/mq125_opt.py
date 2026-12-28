"""Exact cost and lexicographic outcome optimization for the MQ125 scorer.

Each unit lists feasible (SAM calls, correct hand, correct hand and object).
Combine two queries only for pair evaluation. Return witnessed extrema, never
a selector for inference. Training references are required to form these sets.
"""
from itertools import product
import numpy as np
from mq77_policy import require
from mq125_verify import verify

KEYS = ("fewest_joint", "most_joint", "most_hand")
IMPOSSIBLE = -10**12


def pair(first, second):
    return {(a+b, h*g, j*k) for (a, h, j), (b, g, k) in product(first, second)}


def scores(option, scale):
    _, h, j = option
    return np.array([scale*h-j, scale*h+j, scale*j+h], dtype=np.int64)


def table(units):
    """Maximize three scalar encodings per exact cost and retain predecessors."""
    n = len(units)
    require(n > 0, "empty population")
    width = sum(max(v[0] for v in u) for u in units)+1
    values = np.full((3, width), IMPOSSIBLE, np.int64)
    values[:, 0] = 0
    prev = np.full((n, 3, width), -1, np.int8)
    ordered = []
    for i, u in enumerate(units):
        options = sorted(u)
        require(options[0][0] == 0 and all(c in (0, 1, 2) and 0 <= j <= h <= 1
                for c, h, j in options), "bad action")
        ordered.append(options)
        updated = np.full_like(values, IMPOSSIBLE)
        for k, item in enumerate(options):
            c = item[0]
            source = values[:, :width-c]
            candidate = source+scores(item, n+1)[:, None]
            use = (source != IMPOSSIBLE) & (candidate > updated[:, c:])
            updated[:, c:][use] = candidate[use]
            prev[i, :, c:][use] = k
        values = updated
    return ordered, values, prev


def endpoint(dp, limit, exact=False):
    """Resolve ties at minimum cost except for the exact-budget sensitivity."""
    ordered, values, prev = dp
    max_cost = values.shape[1]-1
    require(limit is None or limit >= 0, "negative cost")
    require(not exact or (limit is not None and limit <= max_cost), "exact cost unreachable")
    bound = min(max_cost, limit) if limit is not None else max_cost
    witness = {}
    for r, key in enumerate(KEYS):
        paid = bound if exact else int(np.argmax(values[r, :bound+1]))
        objective = int(values[r, paid])
        require(objective != IMPOSSIBLE, "exact budget unreachable")
        path, position = [], paid
        for i in range(len(ordered)-1, -1, -1):
            k = int(prev[i, r, position])
            require(k >= 0, "unreachable state")
            item = ordered[i][k]
            path.append(item)
            position -= item[0]
        c, h, j = map(sum, zip(*path, strict=True))
        require(position == 0 and c == paid and scores((c, h, j), len(ordered)+1)[r] == objective,
                "cost or utility mismatch")
        witness[key] = dict(cost=c, hand=h, joint=j)
    low, high, rev = [witness[k] for k in KEYS]
    require(low["hand"] == high["hand"] and low["joint"] <= high["joint"] <= rev["joint"],
            "invalid endpoints")
    ext = dict(h_max=low["hand"], j_min_at_h=low["joint"], j_max_at_h=high["joint"],
               j_max=rev["joint"], h_max_at_j=rev["hand"])
    return dict(extrema=ext, witnesses=witness, width=high["joint"]-low["joint"],
                hand_loss=high["hand"]-rev["hand"], joint_loss=rev["joint"]-high["joint"])


def optimize(units, limit):
    dp = table(units)
    results = {}
    for name, bound in (("zero", 0), ("cap", limit), ("unlimited", None)):
        a = endpoint(dp, bound)
        verify(units, bound, a["extrema"])
        results[name] = a
    results["exact"] = endpoint(dp, limit, exact=True)
    return results
