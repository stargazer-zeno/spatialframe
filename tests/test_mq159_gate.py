"""Small synthetic cases for the nested MQ159 comparison."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq159_data import HEADS, validate_colors
from mq159_gate import masks, ridge, predict, features, review, actions, POLICIES


class Nested(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(17)
        self.margins = self.rng.normal(size=(32, len(HEADS)))
        self.colors = self.rng.normal(size=(32, 2))
        self.y = self.rng.choice([-1, 1], size=32)

    def test_color_order_and_mismatched_full(self):
        raw = np.array([[3, 1], [9, -2]])
        h = np.array([-1, 1])
        np.testing.assert_array_equal(validate_colors(raw, h, h, h), [[-3, -1], [9, -2]])
        with self.assertRaisesRegex(ValueError, "order"):
            validate_colors(raw, h, -h, h)
        with self.assertRaisesRegex(ValueError, "Full sign"):
            validate_colors(raw, h, h, -h)
        with self.assertRaisesRegex(ValueError, "Full sign"):
            validate_colors(np.array([[-1, 1], [2, 1]]), h, h, h)

    def test_each_inner_row_exactly_once(self):
        folds = np.arange(32) % 4
        for f in range(4):
            used = np.zeros(32, int)
            for g in range(4):
                if f == g:
                    with self.assertRaises(ValueError):
                        masks(folds, f, g)
                    continue
                ix, train = masks(folds, f, g)
                self.assertFalse(np.isin(folds[ix[train]], [f, g]).any())
                self.assertTrue((folds[ix[~train]] == g).all())
                used[ix[~train]] += 1
            np.testing.assert_array_equal(used, (folds != f).astype(int))

    def test_direction_invariance_and_palette(self):
        p, e, x = features(self.colors, self.margins)
        q, f, z = features(-self.colors[:, ::-1], -self.margins)
        np.testing.assert_array_equal(p, -q)
        np.testing.assert_array_equal(e, f)
        for k in POLICIES:
            np.testing.assert_allclose(x[k], z[k])
        np.testing.assert_allclose(x["body"][:, -1], p*self.margins[:, HEADS.index("body")])
        np.testing.assert_allclose(x["magnitude"][:, -1], abs(x["body"][:, -1]))

    def test_ridge_matches_augmented_least_squares(self):
        x = np.column_stack((self.margins[:, :3], np.ones(32)))
        model = ridge(x, self.y)
        z = (x-np.mean(x, 0))/np.where(np.std(x, 0) == 0, 1, np.std(x, 0))
        design = np.column_stack((np.ones(len(z)), z))
        expected = np.linalg.lstsq(np.vstack((design, np.eye(5)[1:])),
                                   np.r_[self.y, np.zeros(4)], rcond=None)[0]
        np.testing.assert_allclose(predict(model, x), design@expected, atol=1e-12)
        self.assertEqual(model["weight"][-1], 0.)

    def test_empty_training_conflicts_and_ties(self):
        train = np.ones_like(self.colors)
        test = -train
        margins = np.ones_like(self.margins)
        est, rec = review(train, margins, self.y, test, margins)
        self.assertEqual(rec["n"], 0)
        self.assertFalse(actions(np.ones(32, bool), est).any())
        margins[0, 0] = 0
        self.assertFalse(features(test, margins)[1][0])
        est[0, 0] = np.inf
        with self.assertRaises(ValueError):
            actions(np.ones(32, bool), est)

    def test_no_test_batch_dependence(self):
        a = self.colors
        m = self.margins
        many, meta = review(a[:24], m[:24], self.y[:24], a[24:], m[24:])
        one, info = review(a[:24], m[:24], self.y[:24], a[24:25], m[24:25])
        np.testing.assert_allclose(many[0], one[0], atol=1e-12)
        self.assertEqual(meta, info)
        self.assertTrue(info["n"] > 0)
        self.assertAlmostEqual(many[0, 0], 2*info["fixes"]/info["n"]-1)
