"""Synthetic validation of MQ152 controls and scoring. Run via unittest discover."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq151_rank as rank
import mq152_controls as ctrl
import mq152_score as score


class LinearChecks(unittest.TestCase):
    def test_equal_question_weight_for_different_number_of_pairs(self):
        x = np.array([[[1], [2], [0]], [[1], [0], [9]], [[2], [0], [4]]])
        mask = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1]], bool)
        y = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 0]], bool)
        np.testing.assert_allclose(ctrl.fit(x, y, mask), rank.solve([[1], [2], [-1]], [.5, .5, 1.]))

    def test_padding_ties_and_missing_pools(self):
        a = np.array([[3., 3., 100.], [3., 4., np.nan]])
        mask = np.array([[1, 1, 0], [1, 1, 0]], bool)
        np.testing.assert_array_equal(ctrl.choose(a, mask), [0, 1])
        mask[1] = False
        with self.assertRaises(ValueError):
            ctrl.choose(a, mask)

    def test_mirror_swap_and_fold_isolation(self):
        rng = np.random.default_rng(152)
        z = dict(x=rng.normal(size=(16, 2, 14)), context=rng.normal(size=(16, 4)),
                 base=rng.normal(size=(16, 3)), fold=np.arange(16) % 4,
                 delta=rng.choice([-1, 1], size=(16, 3)))
        other = dict(z, x=z["x"][:, ::-1], delta=z["delta"].copy())
        other["delta"][z["fold"] == 0] *= -1
        np.testing.assert_array_equal(ctrl.symmetric(z), ctrl.symmetric(other))
        a, heads = ctrl.switching(z)
        b, changed = ctrl.switching(other)
        for key in a:
            self.assertEqual(heads[key]["0"], changed[key]["0"])
            np.testing.assert_array_equal(a[key][::4], b[key][::4])

    def test_fallback_and_missing_images_count(self):
        rows = [dict(fallback=[1, -1]), dict(fallback=[-1, 1])]
        refs = [dict(group="a", valid=[1], overlap=[.5]), dict(group="a", valid=[1], overlap=[.6]),
                dict(group="b"), dict(group="b")]
        actions = dict(A=[[0, 0], [0, 1]], J=[[0, 1], [0, 1]])
        for m, correct in enumerate((2, 1)):
            acc = score.evaluate(rows, refs, actions, m)
            results = score.panel(acc, refs, pairs=[[0, 1], [2, 3]])
            self.assertEqual(results["n"], 4)
            self.assertEqual(results["counts"]["A"], [2, correct, correct])
            self.assertEqual(results["paired"]["counts"], dict(A=1-m, J=1))
            self.assertEqual(results["comparisons"]["J"]["A"]["net"], m)
