"""Synthetic MQ161 geometry, abstention, budget and leakage checks without archives."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq161_evidence import depth_check, relation
from mq161_policy import act, rank
from mq161_score import opportunity, factors
from mq161_sensitivity import join


class Measurements(unittest.TestCase):
    def test_identity_and_target_are_required(self):
        self.assertEqual(relation(-1, 1, False, True), "identity_unknown")
        self.assertEqual(relation(-1, 1, True, False), "target_unknown")
        self.assertEqual(relation(-1, 0, True, True), "missing")
        self.assertEqual(relation(-1, -1, True, True), "same")
        self.assertEqual(relation(-1, 1, True, True), "opposite")

    def test_depth_composes_heading_and_body_order(self):
        xy, size = [[1, 3], [7, 3]], [10, 5]
        def check(values, h, p):
            return depth_check((size, xy, values, h, p), xy, size, h, p)
        self.assertEqual(check([3., .1], -1, 1), ("same", -1))
        self.assertEqual(check([3., .1], -1, -1), ("same", 1))
        self.assertEqual(check([3., -.1], 1, 1), ("opposite", 0))
        self.assertEqual(check([1e-14, 1.], 1, 1), ("zero", 0))
        with self.assertRaises(AssertionError):
            depth_check((size, xy, [3., .1], 1, 1), xy[::-1], size, 1, 1)

    def test_missing_is_not_joint_failure(self):
        r = opportunity(np.array([0, 1, -1, -1, 1]), np.array([0, 1, 1, -1, -1]), np.ones(5))
        self.assertEqual(r, dict(n=5, both=1, correctable=1, vulnerable=1, both_wrong=1,
                                 missing=1, net=0))

    def test_two_errors_can_cancel(self):
        a = np.array([1, -1, 1, -1, 0])
        h = np.array([1, 1, -1, -1, 1])
        x = factors(a, h, np.ones(5), np.ones(5))
        self.assertEqual(x, dict(n=5, both=1, action=1, mapping=1, cancel=1, missing=1, correct=2))
        self.assertEqual(x, factors(-a, -h, -np.ones(5), np.ones(5)))


class Policies(unittest.TestCase):
    def test_locked_branch_and_measurement_scope(self):
        a = np.ones(7)
        kind = np.array(["original", "geometry", "geometry", "local", "depth", "direct", "single"])
        state = np.array(["opposite", "opposite", "missing", "missing", "same", "na", "na"])
        v, _ = act(a, -a, a, -a, kind, state, np.arange(7) % 4)
        self.assertEqual(np.flatnonzero(v["primary"] != a).tolist(), [1])
        self.assertEqual(np.flatnonzero(v["weak"] != a).tolist(), [1, 2])
        self.assertEqual(np.flatnonzero(v["direct_agree_body"] != a).tolist(), [5])
        self.assertEqual(np.flatnonzero(v["single_agree_native"] != a).tolist(), [])
        self.assertTrue(all(p[0] == 1 for p in v.values()))

    def test_zero_or_unresolved_never_edits(self):
        a = np.ones(4)
        v, _ = act(a, -a*1e-13, a*0, -a, np.array(["direct"]*4), np.array(["na"]*4), np.arange(4))
        self.assertTrue(all((p == a).all() for p in v.values()))

    def test_stratification_with_tiny_strata(self):
        pool = np.array([True, False, True, True, True, True, True])
        w = np.array([.3, 20., -.8, -.1, -.7, .1, .3])
        f = np.array([0, 0, 0, 1, 1, 1, 1])
        r = np.array([1, 1, 1, 1, 1, 0, 0])
        sel, rd, prob = rank(pool, w, f, r)
        self.assertEqual(np.flatnonzero(sel).tolist(), [2, 4, 6])
        self.assertEqual(int(rd.sum()), 3)
        self.assertTrue(np.all(prob[pool] == .5) and prob[1] == 0)
        self.assertFalse(rd[1])
        self.assertTrue(np.array_equal(rd, rank(pool, -w, f, r)[1]))

    def test_no_quota_outside_pool(self):
        a = np.arange(4)
        with self.assertRaises(ValueError):
            rank(a < 2, a, a, a, a == 3)

    def test_disjoint_arms_only(self):
        a = np.arange(4)
        x = np.ones(4)
        self.assertEqual(join(x, a < 2, a >= 2, -x, a == 3).tolist(), [1, 1, 1, -1])
        with self.assertRaises(ValueError):
            join(x, a < 3, a >= 2, -x, a == 3)
        with self.assertRaises(ValueError):
            join(x, a < 2, a >= 2, -x, a == 0)
