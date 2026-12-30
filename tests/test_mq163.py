"""MQ163 synthetic decision and metric tests. No training data required.

Run unittest discovery with test_mq163.py. Check support, signs and accounting.
"""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq163_audit import box_hit
from mq163_policy import (MAIN, CONTROLS, cost, decide, debias, offsets, preference,
                          select)
from mq163_score import random_quota
from mq163_wrists import decompose


class ConflictTest(unittest.TestCase):
    def setUp(self):
        self.p = np.array([1, -1, -1, 1, 1, -1])
        self.active = np.array([True, True, True, True, False, True])
        self.mark = np.array([[-1., -1.], [1., 1.], [1., 1.], [-2., 1.], [2., 2.], [2., 1e-12]])
        self.x = np.sign(self.mark.mean(1))
        self.d = np.array([[1., 1.], [-2., 1.], [1., 2.], [1., 2.], [-1., -1.], [1., 1.]])

    def run_case(self, bias=0.):
        return decide(self.p, self.active, self.x, self.d, self.mark, bias, 11)

    def test_only_stable_opposition(self):
        a, gate, _ = self.run_case()
        np.testing.assert_array_equal(gate, [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(a["U"], [1, 1, 1, 1, 1, -1])
        np.testing.assert_array_equal(a["mean"], [1, -1, 1, 1, 1, -1])
        self.assertNotEqual(a["first"][1], a["second"][1])

    def test_confidence_does_not_override_tie(self):
        self.d[0, 1] = 1e-12
        a, _, _ = self.run_case()
        self.assertEqual(a["U"][0], -1)
        self.assertEqual(a["mean"][0], 1)

    def test_ignore_placeholder_when_no_wrist_vote(self):
        self.mark[4] = [-2., -2.]
        self.x[4] = -1
        a, gate, _ = self.run_case()
        self.assertFalse(gate[4])
        self.assertEqual(a["C"][4], self.p[4])

    def test_swap_orders_invariant_when_bias_reversed(self):
        old = self.run_case(.5)[0]
        self.d = self.d[:, ::-1]
        self.mark = self.mark[:, ::-1]
        new = self.run_case(-.5)[0]
        for key in ("P", "D", "U", "B", "mean", "C"):
            np.testing.assert_array_equal(old[key], new[key])
        np.testing.assert_array_equal(old["first"], new["second"])

    def test_no_change_outside_pool_and_fixed_quota(self):
        a, pool, _ = self.run_case(1.2)
        for k in MAIN:
            for h in CONTROLS:
                v = a[k+"_"+h]
                self.assertEqual(sum(v != a["C"]), sum(a[k] != a["C"]))
                np.testing.assert_array_equal(v[~pool], self.p[~pool])
        self.assertEqual(cost(8, 2, 4, 2)["U"], 16)
        self.assertEqual(cost(8, 2, 4, 2)["P"], 4)

    def test_alignment_guard(self):
        self.x[0] *= -1
        with self.assertRaises(ValueError):
            self.run_case()

    def test_remove_letter_shift(self):
        a = np.array([[3., -1.], [1., -3.]])
        b = debias(a, 2.)
        np.testing.assert_array_equal(a.mean(1), b.mean(1))
        self.assertEqual(preference(a)["BB"], 2)
        self.assertEqual(preference(b), dict(AA=0, BB=0, AB=1, BA=1, tie=0))

    def test_calibration_holds_out_whole_group(self):
        group = np.array([0, 0, 1, 2])
        raw = np.arange(16.).reshape(4, 2, 2)
        old = offsets(raw, group, True)
        raw[:2, :, 0] += 100
        new = offsets(raw, group, True)
        np.testing.assert_array_equal(old[:2], new[:2])
        self.assertFalse(np.array_equal(old[2:], new[2:]))

    def test_stable_ties_and_empty_budget(self):
        a = np.array([0, 1, 1, 1], bool)
        np.testing.assert_array_equal(select(a, 2, np.ones(4)), [0, 1, 1, 0])
        self.assertFalse(select(a, 0, np.ones(4)).any())
        with self.assertRaises(ValueError):
            select(a, 4, np.ones(4))

    def test_random_quota_matches_enumeration(self):
        change = np.array([0, 1, 1, -1, 0, 0, 1])
        for k in range(8):
            dist = random_quota(change, k)
            z = [sum(t) for t in combinations(change, k)]
            self.assertAlmostEqual(np.mean(z), dist["net"])
            self.assertEqual(dist["distribution"], {str(j): z.count(j)/len(z) for j in set(z)})
        self.assertEqual(random_quota(np.array([], int), 0)["net"], 0.)

    def test_iou_boundary(self):
        self.assertTrue(box_hit([0, 0, 2, 1], [0, 0, 1, 1]))
        self.assertFalse(box_hit([0, 0, 2.01, 1], [0, 0, 1, 1]))
        self.assertFalse(box_hit(None, [0, 0, 1, 1]))

    def test_pose_and_action_cancellation(self):
        z = {k: np.array([[1, 1], [-1, -1], [1, 1]]) for k in ("X", "P", "C", "U", "B", "mean")}
        z["h"] = np.array([-1, -1, 0])
        result = decompose(z, np.ones(3, int), np.array([1, 1, 0]), np.array([1, 1, 0], bool))
        v = result["models"]["q4"]["U"]["matched"]
        self.assertEqual([v["n"], v["cancel"], v["mapping"], v["correct"]], [2, 1, 1, 1])
