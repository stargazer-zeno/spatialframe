"""MQ162 synthetic split, algebra, pairing and substitution regressions.

Run unittest discovery with test_mq162.py. No stored states or labels required.
"""
import sys
from pathlib import Path
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq162_fit import assemble, check
from mq162_kernel import centered, freedom, kernels, solve
from mq162_roster import match, profile
from mq162_score import swaps, preview, Interval
from mq162_verify import augmented, blocks


class TestKernels(unittest.TestCase):
    def setUp(self):
        rand = np.random.default_rng(37)
        self.x = {k: rand.standard_normal((10, 7))+10 for k in "IHRVT"}
        self.tr = np.arange(10) % 3 != 0
        self.y = np.array([-1, -1, -1, -1, 1, 1])

    def build(self):
        return kernels({k: x@x.T for k, x in self.x.items()}, self.tr)

    def test_independent_training_and_rectangular_queries(self):
        ks = self.build()
        ref = blocks(self.x, self.tr)
        self.assertEqual(len(ref), 9)
        for key, (g, v) in ref.items():
            z, w, _ = solve(ks[key], self.tr, self.y)
            expected, predicted = augmented(g, v, self.y)
            np.testing.assert_allclose(predicted, z, atol=1e-10)
            np.testing.assert_allclose(expected, w, atol=1e-10)
            self.assertAlmostEqual(g.diagonal().mean(), 1)

    def test_other_holdout_cannot_influence_fit(self):
        before = self.build()
        for v in self.x.values():
            v[0] += 200
        for k, a in self.build().items():
            np.testing.assert_allclose(before[k][1:], a[1:], atol=1e-11)

    def test_repeated_views_and_free_bias(self):
        self.x = {k: self.x["I"] for k in self.x}
        ks = self.build()
        for k in ("IH2", "IHRV2", "separate"):
            np.testing.assert_allclose(ks["I2"], ks[k])
        z, w, _ = solve(ks["I2"], self.tr, np.ones(6))
        np.testing.assert_allclose(w, [0]*6+[1], atol=1e-12)
        np.testing.assert_allclose(z, 1)

    def test_degrees(self):
        self.assertAlmostEqual(freedom(np.eye(5)), 3.)
        self.assertAlmostEqual(freedom(np.full((5, 5), 2.)), 1.)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            solve(self.build()["I"], self.tr, np.ones(10))
        with self.assertRaises(ValueError):
            centered(np.ones((10, 10)), self.tr)
        with self.assertRaises(AssertionError):
            check({"I": np.array([1e-10])}, {"I": [np.array([-1e-10])]})
        with self.assertRaises(ValueError):
            preview("q4", dict(n=1072, actions=609, score_error=0., dual_error=0.))


class TestImageSwap(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(question="Q", options=["L", "R"], sha=i) for i in range(6)]
        self.index = [dict(group=i, fold=int(i == 5)) for i in range(6)]
        self.rows[3]["options"].reverse()
        self.rows[4]["question"] = "Q2"
        self.use = np.ones(6, bool)

    def test_exact_prompt_order_and_fold(self):
        a, p = match(self.rows, self.index, self.use)
        np.testing.assert_array_equal(a, [1, 2, 0, -1, -1, -1])
        z = profile(a, p, self.use, np.array(["direct"]*6), np.zeros(6))
        self.assertEqual([z["n"], z["skipped"], z["options"]], [3, 3, 6])
        self.use[1] = False
        d, _ = match(self.rows, self.index, self.use)
        np.testing.assert_array_equal(d, [2, -1, 0, -1, -1, -1])

    def test_same_source_or_same_bytes_rejected(self):
        self.index[2]["group"] = 0
        with self.assertRaises(ValueError):
            match(self.rows, self.index, self.use)
        self.index[2]["group"] = 2
        self.rows[1]["sha"] = 2
        with self.assertRaises(ValueError):
            match(self.rows, self.index, self.use)

    def test_question_weighting_and_backup(self):
        ids = np.array([0, 3])
        donor = np.array([1, 2, 0, 4, 3])
        group = np.array([0, 0, 0, 3, 3])
        y = np.array([1, -1, 1, -1, 1])
        x = np.array([1, 1e-13, -1, -1, -1])
        r = swaps(x, ids, donor, group, y, np.array([1, 1]), Interval(group[ids]))
        self.assertEqual(r["options"], 3)
        self.assertEqual(r["expected_correct"], 1.5)
        self.assertEqual(r["expected_missing"], 0.5)
        self.assertEqual([r["intact"], r["swapped"], r["changes"], r["sign_changes"]], [2, 2, 0, 1])

    def test_excludes_fixed_points(self):
        with self.assertRaises(ValueError):
            swaps(np.ones(2), np.arange(2), np.arange(2), np.zeros(2),
                  np.ones(2), np.ones(2), Interval(np.zeros(2)))

    def test_preserve_unaffected_and_abstain(self):
        ans = assemble(np.array([1, -1, 1]), np.array([2, 1, 3]),
                       np.array([True, False, True]), np.array([1., 1., -1e-12, -2.]))
        np.testing.assert_array_equal(ans, [1, -1, -1])
