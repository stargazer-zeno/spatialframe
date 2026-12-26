"""MQ45 synthetic tests for kernel agreement, leakage and scoring.

Run unittest discovery with test_mq45*.py. No training files needed.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq25_heads import affine, apply
from mq45_domain import sample, kernel_scores, describe, passed, REPEATS


class Domains(unittest.TestCase):
    def setUp(self):
        self.f = np.repeat(np.arange(4), 16)
        self.y = np.tile([-1, 1], 32)
        self.hand = np.tile([True, True, False, False], 16)

    def test_folds_and_quota(self):
        for k in range(4):
            a = sample(self.f, self.hand, self.y, k)
            for name, source in (("hand", self.hand), ("lower", ~self.hand)):
                ids = a[name]
                self.assertEqual(ids.shape, (REPEATS, 24))
                self.assertTrue(np.all(source[ids] & (self.f[ids] != k)))
                self.assertTrue(np.all(np.diff(ids, axis=1) > 0))
                self.assertFalse(self.y[ids].sum(1).any())

    def test_target_mutation(self):
        flipped = self.y.copy()
        flipped[self.f == 2] *= -1
        a, b = [sample(self.f, self.hand, y, 2) for y in (self.y, flipped)]
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            sample(self.f, self.hand, abs(self.y), 0)

    def test_primal_and_dual(self):
        rng = np.random.default_rng(244)
        train, test = np.arange(19), np.arange(19, 30)
        x = rng.normal(size=(30, 2, 10))+3
        for views in (x, x[:, [0, 0]]):
            z = views.reshape(-1, 10)
            preds = kernel_scores(z @ z.T, train, test, self.y[train])
            ref = apply(views[test], affine(views[train], self.y[train, None]))[..., 0]
            np.testing.assert_allclose(preds, ref, atol=1e-12, rtol=0)

    def test_fail_overlap(self):
        with self.assertRaises(ValueError):
            kernel_scores(np.eye(10), np.array([0, 1]), np.array([1]), self.y[:2])

    def test_average_hits_not_logits(self):
        x = np.array([[-1, 10], [1, 10]])
        pairs = np.array([[0, 1]])
        r, hits = describe(x, self.y[:2], pairs, [pairs])
        np.testing.assert_array_equal(hits, [.5, 1])
        self.assertEqual(r["prompt_rank"], .75)
        self.assertEqual(r["correct"], 1.5)

    def test_gate(self):
        group = dict(versus={"hand": dict(ci=[1, 2], points=1),
                             "text_lower": dict(ci=[.1, 1])},
                     methods={"lower": dict(prompt_rank=.6)})
        model = dict.fromkeys(("foot", "leg", "lower"), group)
        self.assertTrue(passed(model))
        group["versus"]["text_lower"]["ci"][0] = 0
        self.assertFalse(passed(model))
