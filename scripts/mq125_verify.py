"""Independently check MQ125's five at-most-budget extrema by sorted cuts.

Call verify(units, limit, expected) from the scorer, or extrema(units, limit)
for the counts. Each unit lists (SAM cost, hand hit, joint hit) options.
A pair is one unit with both hits already combined. None means unlimited.
"""
from bisect import insort
from itertools import accumulate
from numbers import Integral


def _prices(options, missing):
    """Minimum price for each of 00, 10 and 11. Keep forced free successes."""
    rates = [missing] * 3
    for cost, h, j in options:
        if cost not in (0, 1, 2) or (h, j) not in ((0, 0), (1, 0), (1, 1)):
            raise ValueError("invalid cost or hit flags")
        i = int(h) + int(j)
        rates[i] = min(rates[i], int(cost))
    if min(rates) != 0:
        raise ValueError("each unit needs a zero-cost option")
    return rates


def _count(prices, limit):
    # Every unit has a free alternative. One hit per unit makes sorting exact.
    return sum(s <= limit for s in accumulate(sorted(prices)))


def extrema(units, limit):
    """Compute the extrema using O(n²) time and O(n) extra space, no budget DP."""
    if limit is None:
        limit = 2 * len(units)
    if not isinstance(limit, Integral) or limit < 0:
        raise ValueError("limit must be a nonnegative integer or None")
    budget = min(int(limit), 2 * len(units))
    prices = [_prices(u, budget + 1) for u in units]
    h = _count((min(d, b) for z, d, b in prices), budget)
    j = _count((b for z, d, b in prices), budget)

    # Assign 00 everywhere as a bookkeeping baseline. Replacing it by 11
    # costs b-z, and by 10 costs d-z. Missing states still cost budget+1 in
    # the final sum, even when a replacement delta is negative.
    base = sum(z for z, d, b in prices)
    order = sorted(prices, key=lambda row: row[2] - row[1])
    left = []
    right = sorted(d - z for z, d, b in order)
    low, high, reverse = j + 1, -1, -1

    # At fixed counts, swapping an earlier 10 and a later 11 never costs
    # more. Thus some optimum puts all 11 before all 10, with 00 anywhere.
    # At each cut choose the cheapest required deltas on the two sides.
    for cut in range(len(order) + 1):
        joint = list(accumulate(left, initial=0))
        hand_only = list(accumulate(right, initial=0))
        for m in range(max(0, h - len(right)), min(j, cut) + 1):
            if base + joint[m] + hand_only[h - m] <= budget:
                low, high = min(low, m), max(high, m)
        if j <= cut:
            for extra in range(min(h - j, len(right)), -1, -1):
                if base + joint[j] + hand_only[extra] <= budget:
                    reverse = max(reverse, j + extra)
                    break
        if cut < len(order):
            z, d, b = order[cut]
            insort(left, b - z)
            right.remove(d - z)

    if not (0 <= low <= high <= j <= reverse <= h):
        raise ValueError("no consistent extremal assignments")
    return dict(h_max=h, j_min_at_h=low, j_max_at_h=high, j_max=j, h_max_at_j=reverse)


def verify(units, limit, expected):
    """Raise ValueError on any mismatch with the main optimizer."""
    actual = extrema(units, limit)
    if actual != expected:
        raise ValueError(f"MQ125 extrema mismatch at limit={limit}: {actual} != {expected}")
    return actual
