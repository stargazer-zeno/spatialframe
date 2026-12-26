"""Synthetic checks for the archived single-view student. Run unittest discover -s tests -p 'test_mq36*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq28_heads import ridge
from mq36_heads import features, crossfit, targets, fit, predict, combine, ridge_columns
from mq36_run import run
from mq36_stats import mse_results, evaluate, BASE, ARMS, SHUFFLES


class SingleView(unittest.TestCase):
    def setUp(self):
        self.z = np.random.default_rng(42).normal(size=(16, 2, 10))
        self.f = np.arange(16) % 4
        self.g = np.arange(16)

    def test_raw_order(self):
        z = np.zeros((1, 10))
        z[:, 8:] = 2.
        r, x, u = features(z, 1)
        np.testing.assert_allclose(r, [2.])
        np.testing.assert_allclose(x, [[2, 2, -1, -2, -2]])
        self.assertEqual(u.shape, (1, 11))

    def test_additive_constant(self):
        for v, w in zip(features(self.z[:, 0], 0), features(self.z[:, 0]+100, 0)):
            np.testing.assert_allclose(v, w, atol=1e-12)

    def test_single_direction_independent(self):
        p = fit(self.z[:12], 2, 7)
        batch = predict(self.z[12:, 0], 0, p)
        self.assertEqual(batch.shape, (4, 11))
        np.testing.assert_allclose(predict(self.z[13:14, 0], 0, p), batch[1:2], atol=1e-12)

    def test_no_complement_leakage(self):
        before, params = crossfit(self.z, self.f, self.g, 9)
        for j in (0, 1):
            z = self.z.copy()
            z[self.f == 1, 1-j, 9] += 200
            after, changed = crossfit(z, self.f, self.g, 9)
            np.testing.assert_array_equal(before[self.f == 1, j], after[self.f == 1, j])
            self.assertFalse(np.array_equal(before[:, 1-j], after[:, 1-j]))
            for k in params:
                if k.startswith("fold1_"):
                    np.testing.assert_array_equal(params[k], changed[k])

    def test_cross_group(self):
        self.g[2] = self.g[3]
        with self.assertRaises(ValueError):
            crossfit(self.z, self.f, self.g, 3)

    def test_null_bijection(self):
        a, b = np.arange(5.), np.arange(5.)*10
        y = targets(a, b, 0, 25)
        for col in y.T:
            np.testing.assert_array_equal(np.sort(col[:5]), np.sort(col[5:]))
            np.testing.assert_array_equal(np.sort(2*col[:5]-a), b)
            np.testing.assert_array_equal(np.sort(2*col[5:]-b), a)
        np.testing.assert_array_equal(y[:, 0], np.tile((a+b)/2, 2))
        np.testing.assert_array_equal(y, targets(a, b, 0, 25))

    def test_same_regularization(self):
        x = self.z[:, 0].copy()
        x[:, 2] = 1
        y = self.z[:, 1]
        ref = np.stack([ridge(x, col) for col in y.T], axis=1)
        np.testing.assert_allclose(ridge_columns(x, y), ref, atol=1e-12)

    def test_invalid_records(self):
        with self.assertRaises(ValueError):
            features(self.z[:, 0, :9], 0)
        self.z[1, 1, 4] = np.nan
        with self.assertRaises(ValueError):
            fit(self.z, 1, 3)

    def test_orientation(self):
        w = np.tile([0., 1., 0.], (2, 1))
        h = np.array([1, -1])
        for j in (0, 1):
            p = combine(np.zeros(2), np.ones(2), np.tile([-2., 1., 2.], (2, 1)), h, j, w, w)
            np.testing.assert_array_equal(p, np.array([[1, 0, -1], [-1, 0, 1]])*(1-2*j))
        with self.assertRaises(ValueError):
            combine(np.zeros(2), np.ones(2), np.zeros((2, 1)), h*0, 0, w, w)

    def test_wrong_axis_error(self):
        raw = np.array([[1., 5.], [2., -1.]])
        pred = np.tile(raw[:, :, None], (1, 1, len(ARMS)+SHUFFLES))
        pred[:, :, 3] = raw[:, ::-1]
        r = mse_results(raw, pred, np.arange(2))
        self.assertEqual(r["mse"]["paired"], 0.)
        self.assertEqual(r["mse"]["scalar"], 12.5)
        self.assertEqual(r["shuffled_le"], 0)
        self.assertTrue(r["extra_signal"])

    def test_sensitivity_cannot_replace_accuracy(self):
        d = {k: np.ones((3, 4)) for k in (*BASE, *ARMS)}
        d.update(h=np.array([1, -1, 0]), raw=np.ones((2, 2)),
                 predicted=np.ones((2, 2, 4+SHUFFLES)))
        d["M"][0, 0] = -1
        r = evaluate(d, np.ones(3), np.arange(3))
        self.assertEqual(r["methods"]["M"]["sensitive"], 1)
        self.assertFalse(r["replace"])
        d["paired"][2, 1] = -1
        with self.assertRaises(ValueError):
            evaluate(d, np.ones(3), np.arange(3))

    @patch("mq36_run.labels")
    @patch("mq36_run.verify_old", side_effect=ValueError("changed archive"))
    def test_drift_prevents_scoring(self, check, labels):
        with self.assertRaises(ValueError):
            run(*([None]*7))
        labels.assert_not_called()
