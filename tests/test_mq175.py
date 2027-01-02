"""Test MQ175 on synthetic allocations, fees and ternary predictions.

python -B -m unittest discover -s tests -p 'test_mq175.py' -v
No access to archived labels or model outputs.
"""
from itertools import product
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq175_audit import decide, schedule
from mq175_policy import majority, rotations, comparisons, designs, materialize, early, cross
from mq175_stats import grouped, moves, outcome, summary


class Votes(unittest.TestCase):
    def test_exhaustive(self):
        a = np.array(list(product([-1, 0, 1], repeat=3)))
        expected = [next((k for k in [-1, 1] if list(r).count(k) > 1), 0) for r in a]
        np.testing.assert_array_equal(majority(a), expected)
        np.testing.assert_array_equal(decide(a), expected)

    def test_empty_is_not_wrong(self):
        z = np.array([[[0, -1, -1]], [[1, 0, -1]], [[-1, -1, -1]], [[1, 0, 0]]])
        t = outcome(z, np.ones(4))
        r = summary(t, t)
        self.assertEqual((r["missed"], r["wrong"], r["undecided"], r["majority"]), (2, 1, 2, 0))
        self.assertEqual(r["abstain"], [1, 2, 1])

    def test_not_binary(self):
        with self.assertRaises(ValueError):
            majority(np.array([[2, 1, 1]]))

    def test_grouped(self):
        r = grouped(np.array([2, -2, 1]), np.array([5, 5, 0]), 3)
        self.assertEqual((r["active"], r["p"], r["groups"]), (1, 1., 2))
        self.assertAlmostEqual(r["delta_pp"], 100/9)
        q = grouped(np.array([2, 2, 1]), np.arange(3), 3)
        self.assertAlmostEqual(q["p"], .25)

    def test_grouped_zero(self):
        z = grouped(np.array([0, 0]), np.array([4, 5]), 3)
        self.assertEqual(z["interval_pp"], [0., 0.])
        self.assertEqual(z["p"], 1.)

    def test_cross_round_cancellation(self):
        a = np.array([[True, False, True], [False, True, True]])
        b = np.array([[False, True, True], [False, True, False]])
        z = moves(a, b)
        self.assertEqual((z["questions_up"], z["questions_down"], z["increases"],
                          z["decreases"], z["net"]), (1, 0, 2, 1, 1))


class Calls(unittest.TestCase):
    def setUp(self):
        self.use = np.array([True, False, True])
        self.keys = ["a", "b", "c"]
        self.plan = designs(self.use, self.keys)
        self.cost = np.arange(3*4*11).reshape(3, 4, 11)
        self.v = np.ones((3, 4, 3), int)
        self.v[:, 1:] = np.array([[-1, -1, 0], [1, 0, -1], [0, 1, 1]])

    def test_every_design(self):
        for name, calls in self.plan.items():
            check = [schedule(name, a, h) for a, h in zip(self.use, self.keys)]
            np.testing.assert_array_equal(calls, check)
            if not name.startswith("raw_"):
                self.assertTrue((calls[1] == 0).all())

    def test_cost_and_vote_balance(self):
        for a, b in comparisons():
            ra, ca = materialize(self.v, self.cost, self.plan[a])
            rb, cb = materialize(self.v, self.cost, self.plan[b])
            np.testing.assert_array_equal(np.sort(ra, 1), np.sort(rb, 1))
            np.testing.assert_array_equal(ca.sum(1), cb.sum(1))

    def test_charges(self):
        z = self.plan["X_12"]
        a, c = materialize(self.v, self.cost, z)
        np.testing.assert_array_equal(c[0, 0], [0, 1, 33, 35, 33, 36, 37, 38, 6, 7, 8, 9, 10])
        np.testing.assert_array_equal(a[0, 0], [1, 1, 1])
        _, raw = materialize(self.v, self.cost, self.plan["raw_X"], True)
        np.testing.assert_array_equal(raw[0, 0, 8:], np.arange(39, 44))

    def test_no_inconsistent_archive(self):
        with self.assertRaises(ValueError):
            materialize(self.v, self.cost, self.plan["X_12"], True)

    def test_masks(self):
        for k in (1, 2):
            a, b = rotations(self.use, np.arange(3), k)
            self.assertTrue((b[self.use].sum(2) == k).all())
            self.assertTrue(np.isin(a.sum(2), [0, 3]).all())
            np.testing.assert_array_equal(a.sum(1), b.sum(1))

    def test_no_bad_layout(self):
        with self.assertRaises(ValueError):
            rotations(self.use, np.arange(3), 3)
        with self.assertRaises(ValueError):
            cross(self.use, 1)

    def test_early_consensus(self):
        s = self.plan["L_stagger2"]
        a, c = materialize(self.v, self.cost, s)
        skip, saved = early(s, a, self.v[:, 0], self.use, c)
        self.assertEqual(skip.sum(), 4)
        self.assertFalse(skip[:, :, 0].any())
        self.assertFalse(saved[:, :, 8:].any())
        np.testing.assert_array_equal(majority(a), majority(np.where(skip, 0, a)))

    def test_negative_control(self):
        for k in ("D", "L", "X"):
            a, _ = materialize(self.v, self.cost, self.plan[k+"_stagger1"])
            self.assertTrue((majority(a) == 1).all())

    def test_cross_requires_two_sensitive_models(self):
        votes = self.v.copy()
        votes[:, 2, :2] = votes[:, 1, :2]
        same, mixed = cross(self.use, 2)
        a, _ = materialize(votes, self.cost, same)
        b, _ = materialize(votes, self.cost, mixed)
        np.testing.assert_array_equal(np.sort(majority(a), 1), np.sort(majority(b), 1))
