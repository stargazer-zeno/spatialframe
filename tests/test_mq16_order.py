"""Check MQ16 option-order baselines on synthetic data with unittest discover."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mq16_order import train_views, predict, summarize


class TestOrder(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.a, self.b = rng.normal(size=(2, 24, 6))
        self.y = np.tile([-1, 1], 12)
        self.folds = np.repeat(np.arange(4), 6)

    def test_same_as_equal_supervision(self):
        a, b = self.a, self.b
        center = np.vstack([a, b]).mean(axis=0)
        scale2 = np.mean(np.sum(((a + b) / 2 - center) ** 2, axis=1))
        design = np.vstack([a, b]) - center
        target = np.tile(self.y - self.y.mean(), 2)
        ref = np.linalg.solve(design.T @ design + 2 * scale2 * np.eye(a.shape[1]),
                              design.T @ target)
        w, bias = train_views(a, b, self.y)
        np.testing.assert_allclose(w, ref, atol=1e-12)
        self.assertAlmostEqual(bias, self.y.mean() - center @ w)

    def test_held_out_labels(self):
        p = predict(self.a, self.b, self.y, self.folds)
        mask = self.folds == 2
        q = predict(self.a, self.b, np.where(mask, -self.y, self.y), self.folds)
        for key in p:
            np.testing.assert_array_equal(p[key][:, mask], q[key][:, mask])

    def test_four_requires_both_orders_of_both_images(self):
        scores = {k: np.tile(self.y, (2, 1)) for k in ('original', 'random', 'both')}
        scores['both'][1, :3] = 0
        rows = [dict(question=str(i // 2)) for i in range(len(self.y))]
        out = summarize(scores, self.y, rows, np.array(['hand'] * len(rows)),
                        np.arange(len(rows)).reshape(-1, 2))
        self.assertEqual(out['arms']['both']['both_orders'], 21)
        self.assertEqual(out['arms']['both']['four'], 10)
        self.assertEqual(out['both_vs']['original']['four']['losses'], 2)
