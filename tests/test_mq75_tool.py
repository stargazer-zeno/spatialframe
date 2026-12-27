"""Exercise single-query referral, leakage and screen logic on synthetic data.

Use python -B -m unittest discover -s tests -p 'test_mq75_tool.py'.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq75_contact import decide
from mq75_audit import routing
from mq75_score import CONTROLS, contrast, effects, passes


class Referral(unittest.TestCase):
    def test_interval_and_swap(self):
        lo = np.array([[0., .2], [.3, .4], [.1, .05], [0., 0.]])
        hi = np.array([[.1, .3], [.4, .6], [.4, .3], [0., 0.]])
        centers = np.array([[1., 0.]] * 4)
        forced, safe = decide(lo, hi, centers)
        np.testing.assert_array_equal(forced, [1, 1, -1, -1])
        np.testing.assert_array_equal(safe, [1, 0, 0, 0])
        flip = decide(*(a[:, ::-1] for a in [lo, hi, centers]))
        np.testing.assert_array_equal(flip, [-forced, -safe])
        for j in np.linspace(0., 1., 10):
            for k in np.linspace(0., 1., 10):
                s = lo + (hi - lo) * [j, k]
                self.assertTrue(np.all((safe == 0) | (safe == np.sign(s[:, 1] - s[:, 0]))))

    def test_invalid(self):
        for bad in [[0, -1], [np.nan, 1], [0, .1], [1, 1, 1]]:
            with self.assertRaises(ValueError):
                decide([0, .2], bad, [1, 0])

    def test_ceiling(self):
        y = np.array([[1, -1], [1, 0]])
        forced = np.array([[-1, 1], [1, 0]])
        safe = np.array([[-1, 0], [0, 0]])
        row = routing(y, forced, safe, {"opposite": -forced})
        self.assertEqual((row["deferred"], row["deferred_errors"], row["ceiling"]), (2, 1, 2))
        self.assertEqual(row["on_deferral"]["opposite"]["combined"]["all_targets"], 1)
        with self.assertRaises(ValueError):
            routing(y, forced, -safe, {})

    def test_margin_selectivity_requires_interaction(self):
        # Same local evidence on both queries, different global distances.
        x = np.zeros((1, 2, 2, 6))
        x[:, :, :, 2] = [1., 1.]
        x[0, 0, 1, 0] = 2.
        x[0, 1, 0, 0] = 2.
        y = np.array([[1., -1.]])
        row = effects(x, y, np.ones((1, 6)), y * 2)
        self.assertEqual(row["positive_hands"], 0)
        self.assertEqual(row["mean_absolute_response_difference"], 0.)

    def test_bootstrap_resamples_people(self):
        result = contrast(np.array([1, 1, 0]), np.array([0, 0, 1]), np.ones(3),
                          np.array([0, 0, 1]), np.array([[2, 0], [0, 2]]))
        self.assertAlmostEqual(result["pp"], 100 / 3)
        np.testing.assert_allclose(result["ci95"], [-95, 95])

    def test_screen(self):
        rows = {k: {"both": {"ci95": [.1, .4]}, "single": {"pp": 0},
                    "all_targets": {"pp": 0}} for k in CONTROLS}
        self.assertTrue(passes(rows))
        rows["S"]["both"]["ci95"][0] = 0.
        self.assertFalse(passes(rows))
        rows["S"]["both"]["ci95"][0] = .1
        rows["G"]["single"]["pp"] = -.01
        self.assertFalse(passes(rows))
