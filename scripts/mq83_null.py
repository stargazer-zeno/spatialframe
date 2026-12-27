"""Exact blockwise random reassignment distribution for MQ83.

No permutations are selected to improve predictions. Fixed rows contribute fixed hits.
"""
from math import comb
import numpy as np
from mq77_policy import require

SEED, DRAWS = 20261227, 10000


def histogram(needed, positives):
    """Counts of assignments by correct answers, including tied actions.

    Choose x positive signs among r positive needs, t among tied rows and
    the rest among negative needs. Each subset has equal probability.
    """
    n, k = len(needed), int(positives)
    r, m = int(sum(needed == 1)), int(sum(needed == -1))
    z = n-r-m
    require(0 <= k <= n and int(sum(needed == 0)) == z, "null domain")
    out = [0]*(n+1)
    for t in range(min(z, k)+1):
        for x in range(max(0, k-t-m), min(r, k-t)+1):
            wrong = k-t-x
            out[x+m-wrong] += comb(z, t)*comb(r, x)*comb(m, wrong)
    require(sum(out) == comb(n, k), "assignment count")
    return np.asarray(out, dtype=object)


def reference(hand, action, y, blocks, fixed):
    """Paired subset only. Randomize signs even on ties. fixed = other hits."""
    require(hand.shape == action.shape == y.shape == blocks.shape and hand.ndim == 1 and
            np.isin(hand, [-1, 1]).all() and np.isin(y, [-1, 1]).all()
            and np.isin(action, [-1, 0, 1]).all() and fixed >= 0, "reference")
    need = action*y
    mass = np.array([1], dtype=object)
    rng = np.random.default_rng(SEED)
    sims = np.full(DRAWS, fixed, dtype=int)
    flips = np.zeros(DRAWS, dtype=int)
    mixed = exchangeable = variable = 0
    moves = 0.
    expected = float(fixed)
    labels = np.unique(blocks)
    for key in labels:
        idx = blocks == key
        h, want = hand[idx], need[idx]
        n, k = len(h), int(sum(h == 1))
        counts = histogram(want, k)
        mass = np.convolve(mass, counts)
        variable += int(np.count_nonzero(counts) > 1)
        expected += (int(sum(want == 1))*k + int(sum(want == -1))*(n-k))/n
        if 0 < k < n:
            mixed += 1
            exchangeable += n
            moves += 2*k*(n-k)/n
            perm = rng.permuted(np.broadcast_to(h, (DRAWS, n)), axis=1)
            sims += (perm == want).sum(axis=1)
            flips += (perm != h).sum(axis=1)
        else:
            sims += int(sum(h == want))
    observed = int(fixed + sum(hand == need))
    total = sum(mass)
    require(mass[observed-fixed] > 0, "observed out of support")
    mean = fixed + sum(i*w for i, w in enumerate(mass))/total
    np.testing.assert_allclose(expected, mean, atol=1e-10, rtol=0)
    for simulated, exact in ((sims, mean), (flips, moves)):
        require(abs(simulated.mean()-exact) <= 7*simulated.std()/DRAWS**.5 + .001, "simulation")
    # Compare integers to avoid CDF rounding at a quantile boundary.
    def pick(t):
        return int(fixed + next(i for i, v in enumerate(mass.cumsum()) if 40*v >= t*total))
    return dict(blocks=len(labels), mixed=mixed, exchangeable=exchangeable,
                variable=variable, expected_changes=moves, observed=observed,
                expected=mean, interval=[pick(1), pick(39)], net=observed-mean,
                unchanged=1/total, equal=mass[observed-fixed]/total,
                upper=sum(mass[observed-fixed:])/total, assignments=str(total),
                draws=DRAWS, seed=SEED, simulated_mean=float(sims.mean()),
                simulated_changes=float(flips.mean()))
