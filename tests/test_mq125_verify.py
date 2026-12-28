"""Exhaustive synthetic checks for the MQ125 sorted-cut verifier.

Run python -B -m unittest discover -s tests -p 'test_mq125_verify.py' -v.
Only in-memory mock action sets are used.
"""
from itertools import combinations_with_replacement, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq125_verify import extrema, verify


def exhaustive(units, limit):
    scored = set()
    for actions in product(*units):
        if limit is None or sum(a[0] for a in actions) <= limit:
            scored.add((sum(a[1] for a in actions), sum(a[2] for a in actions)))
    h_best = max(h for h, j in scored)
    j_best = max(j for h, j in scored)
    tied = [j for h, j in scored if h == h_best]
    return dict(h_max=h_best, j_min_at_h=min(tied), j_max_at_h=max(tied),
                j_max=j_best, h_max_at_j=max(h for h, j in scored if j == j_best))


class SortedCutTests(unittest.TestCase):
    def test_shared_budget_conflict(self):
        # A joint hit costs two calls, while two separate hand hits cost one each.
        units = [{(0, 0, 0), (2, 1, 1)}, {(0, 0, 0), (1, 1, 0)}, {(0, 0, 0), (1, 1, 0)}]
        verify(units, 2, dict(h_max=2, j_min_at_h=0, j_max_at_h=0, j_max=1, h_max_at_j=1))
        for limit in (0, 1, 3, 4, None):
            verify(units, limit, exhaustive(units, limit))

    def test_forced_and_tied_free_success(self):
        units = [{(0, 1, 1)}, {(0, 1, 0), (0, 1, 1)}, {(0, 1, 0)}, {(0, 0, 0)}]
        verify(units, 0, dict(h_max=3, j_min_at_h=1, j_max_at_h=2, j_max=2, h_max_at_j=3))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify(units, None, dict(exhaustive(units, None), j_min_at_h=0))

    def test_pair_product(self):
        first = {(0, 1, 0), (1, 1, 1)}
        second = {(0, 0, 0), (1, 1, 1)}
        pair = {(a + b, h * g, j * k) for a, h, j in first for b, g, k in second}
        for limit in (0, 1, 2, 3, None):
            verify([pair, pair], limit, exhaustive([pair, pair], limit))

    def test_all_small_price_profiles(self):
        # Every state can cost 0, 1, 2 or be absent. Enumerate all two-unit
        # combinations with a free option, including equal exchange costs.
        profiles = [{(cost, h, j) for cost, (h, j) in zip(prices, ((0, 0), (1, 0), (1, 1)))
                     if cost is not None}
                    for prices in product((0, 1, 2, None), repeat=3) if 0 in prices]
        for units in combinations_with_replacement(profiles, 2):
            for limit in (0, 1, 2, 3, None):
                self.assertEqual(extrema(units, limit), exhaustive(units, limit), (units, limit))

    def test_large_ties(self):
        units = [{(0, 0, 0), (1, 1, 0), (2, 1, 0), (1, 1, 1)}] * 794
        verify(units, 320, dict(h_max=320, j_min_at_h=0, j_max_at_h=320,
                                j_max=320, h_max_at_j=320))

    def test_empty_or_invalid(self):
        verify([], None, exhaustive([], None))
        for unit in (set(), {(1, 1, 1)}, {(0, 0, 1)}, {(0, 1, 0), (3, 1, 1)}):
            with self.assertRaises(ValueError):
                extrema([unit], 0)
        with self.assertRaises(ValueError):
            extrema([], -1)
