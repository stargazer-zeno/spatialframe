"""MQ164 synthetic tests. Run unittest discovery with test_mq164.py.

Exercise mixed-slot orientation, strict decisions, donor support and quotas.
"""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq164_policy import comparison, rotations, top, decide, scramble, RANKS
from mq164_lock import costs, expand
from mq164_audit import criterion


def columns(a, b):
    return np.repeat(np.column_stack([a, b])[:, :, None], 2, axis=2).astype(float)


class EvidenceTest(unittest.TestCase):
    def test_recover_ba_and_repeat_orientation(self):
        c = columns([4, -1], [3, -6])
        r = columns([1, 0], [-2, 6])
        z = comparison(c, r)
        np.testing.assert_array_equal(z["t"], [1, -1])
        np.testing.assert_array_equal(z["stable"], [True, True])
        np.testing.assert_array_equal(z["accept"], [True, False])

    def test_shift_all_slot_scores(self):
        c = columns([2, 4], [3, 1])
        r = columns([1, 0], [0, -2])
        v = comparison(c, r)
        w = comparison(c+np.array([[[9.], [-9.]]]), r+9)
        np.testing.assert_allclose(v["score"], w["score"])
        self.assertNotEqual(v["stable"].tolist(), w["stable"].tolist())

    def test_duplicate_order_is_unobservable(self):
        rng = np.random.default_rng(437)
        c, r = rng.normal(size=(2, 64, 2, 2))
        v, w = comparison(c, r), comparison(c, r[:, ::-1])
        np.testing.assert_array_equal(v["accept"], w["accept"])
        ab, rev = c.mean(2).T
        aa, bb = r.mean(2).T
        np.testing.assert_allclose(v["score"], criterion(ab, -rev, aa, bb), atol=1e-12)

    def test_border_tie_and_nan(self):
        c = columns([3, 2, 3, 4], [0, -2, 0, 0])
        r = columns([0, 1, 1e-12, 2e-12], [1, 1, 1, 1])
        np.testing.assert_array_equal(comparison(c, r)["accept"], [False, False, False, True])
        c[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            comparison(c, r)

    def test_stability_and_substitution_are_distinct(self):
        c = columns([4, 1], [-1, 1])
        r = columns([2, 2], [3, 0])
        v = comparison(c, r)
        np.testing.assert_array_equal(v["stable"], [False, True])
        np.testing.assert_array_equal(v["accept"], [True, False])

    def test_expansion_fixes_rest(self):
        z = expand(np.array([1, -1]), np.array([2, 1]), np.array([1, 1, -1, -1]))
        np.testing.assert_array_equal(z, [1, -1, 1, -1])


class DonorTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261230)
        self.group = np.array([0, 0, 1, 2, 2, 2])
        self.pool = np.array([True, True, True, False, True, True])
        self.c = columns(np.ones(6), np.full(6, 2))
        self.r = columns([0, 5, 0, 2, 0, 0], [0, 3, 0, 1, .5, 2])

    def test_permutations(self):
        fixed, grid, mobile = rotations(self.group, self.rng, 47)
        np.testing.assert_array_equal(fixed, [1, 0, 2, 4, 5, 3])
        self.assertEqual(int(sum(mobile)), 5)
        self.assertTrue((grid[:, 2] == 2).all())
        self.assertTrue(np.all(self.group[grid] == self.group))

    def test_marginals_and_singletons(self):
        v = comparison(self.c, self.r)
        z = scramble(v, self.pool, self.group, self.rng, 100)
        np.testing.assert_allclose(z["chance"], [0, 1, 1, 0, 0, .5])
        self.assertTrue(z["quota"][:, 2].all())
        self.assertTrue((z["quota"].sum(1) == 3).all())

    def test_no_donor_preserves_real_actions(self):
        v = comparison(self.c, self.r)
        z = scramble(v, self.pool, np.arange(6), self.rng, 31)
        for key in ("quota", "threshold", "chance"):
            self.assertTrue(np.all(z[key] == (self.pool & v["accept"])))

    def test_quota_tie_break_and_invalid(self):
        np.testing.assert_array_equal(top(self.pool, np.ones(6), 2), [1, 1, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            top(self.pool, np.ones(6), 6)

    def test_preserve_nonconflict_and_quota(self):
        h = np.array([1, -1, 1, -1, -1, 1])
        a = np.where(self.pool, -h, h)
        votes, _ = decide(self.c, self.r, h, a, self.group, 0)
        for k in RANKS:
            self.assertEqual(int(sum(votes[k] != a)), 3)
        self.assertTrue(all(v[3] == a[3] for v in votes.values()))
        self.assertEqual(votes["replace"][4], -1)

    def test_input_budget(self):
        fees = costs(242, 128, 17, 354, 98, False)
        self.assertEqual([fees[k] for k in ("base", "crop", "stable", "replace", "rotate")],
                         [354, 610, 866, 934, 1378])
