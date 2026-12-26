"""Synthetic controls for MQ28 policy fitting, accounting and isolation.

Usage: python -B -m unittest discover -s tests -p 'test_mq28*.py' -v.
All values are synthetic, including the four-way split.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq16_score import Cluster
from mq28_fit import alignment, refits, nested
from mq28_heads import answer, basic, features, infer, ridge, quotas, top, choose, train_switch
from mq28_score import paths, policy, diagnose, validate


class Margins(unittest.TestCase):
    def test_disagreement(self):
        x = np.array([[2., 3], [-4, -1], [0, 1], [1, -1], [0, 0], [1e-14, -3]])
        m, d, u = basic(x)
        np.testing.assert_allclose(x.prod(1), m*m-d*d, atol=1e-12)
        np.testing.assert_array_equal(u, [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(answer(x), [1, -1, 1, 0, 0, -1])

    def test_swapped_views(self):
        x = np.array([[2., -3], [-4, -1], [-2, 1]])
        a = features(x, np.ones(3), -1.5)
        b = features(x[:, ::-1], np.ones(3), 1.5)
        np.testing.assert_array_equal(a, b)

    def test_no_pseudo_orders(self):
        with self.assertRaises(ValueError):
            features(np.ones((2, 2)), np.array([0, 1]), 0.)

    def test_free_intercept(self):
        x = np.array([[3., -2], [3, 2], [3, 2], [3, -2]])
        y = np.array([2., 4., 4., 2.])
        np.testing.assert_allclose(ridge(x, y), [0., .5/1.1, 3.])

    def test_standardization(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(25, 4))
        y = rng.normal(size=25)
        v = x * [.1, 3, 7, 4] + 3
        np.testing.assert_allclose(infer(v, ridge(v, y)), infer(x, ridge(x, y)), atol=1e-12)

    def test_budget(self):
        np.testing.assert_array_equal(quotas([67, 38, 34, 45], 46), [17, 10, 8, 11])
        np.testing.assert_array_equal(quotas([0, 1, 2], 3), [0, 1, 2])
        np.testing.assert_array_equal(top(np.array([2., 2, 1, 3]), 2), [1, 0, 0, 1])
        with self.assertRaises(ValueError):
            quotas([1], 2)

    def test_training_zero_gain(self):
        first = np.array([[1., 2], [3, -1], [-2, -2]])
        h = np.ones(3)
        fit = train_switch(first, first, h, np.ones(3))
        masks, gains = choose(first, h, fit, 2)
        self.assertFalse(masks["main"].any())
        self.assertEqual(masks["fixed_main"].sum(), 2)
        self.assertTrue(all((v == 0).all() for v in gains.values()))


class Accounting(unittest.TestCase):
    def test_coverage(self):
        jobs = [dict(id=3), dict(id=4), dict(id=7)]
        idx = [dict(id=7, part="hand"), dict(id=4, part="arm"), dict(id=3, part="hand")]
        np.testing.assert_array_equal(alignment(jobs, [1, 0, 1], idx), [2, -1, 0])
        with self.assertRaises(ValueError):
            alignment(jobs, [1, 1, 1], idx)
        with self.assertRaises(ValueError):
            alignment([jobs[0], jobs[0]], [1, 0], idx)

    def test_reverse_direction_fallback(self):
        v = dict(A=np.array([1, 1]), S=np.array([-1, -1]), B=np.array([1, 0]))
        for pair in ("BS", "SB", "BA", "AB"):
            a, b = paths(v, pair, np.array([True, False]))
            self.assertEqual(a[1], b[1])
            self.assertEqual(a[1], -1 if "S" in pair else 1)

    def test_coverage_cost(self):
        base = np.array([-1, 1, 1])
        alt = np.array([1, -1, 0])
        review = np.array([True, True, False])
        boot = Cluster(["q", "q", "r"])
        for direct, cost in ((True, 6), (False, 10)):
            hit, stats = policy(base, alt, review, np.ones(3), boot, direct)
            self.assertEqual((stats["inputs"], stats["gains"], stats["losses"]), (cost, 1, 1))
            self.assertEqual(hit.tolist(), [True, False, True])

    def test_stable_error_and_ties(self):
        first = np.array([[-1., -2], [-1, 1], [1, 2], [0, 3]])
        r = diagnose(first, np.array([1, 1, -1, 0]), np.ones(4))
        self.assertEqual(r["stable"], dict(n=2, correct=1, wrong=1, ties=0, gains=1, losses=1))
        self.assertEqual(r["unstable"], dict(n=2, correct=1, wrong=0, ties=1, gains=1, losses=1))


class Isolation(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(34)
        n = 48
        self.x = rng.normal(size=(n, 2, 13))
        self.y = rng.choice([-1, 1], n)
        self.v = dict(A=rng.normal(size=(n, 2)), B=rng.normal(size=(n, 2)),
                      h=rng.choice([-1, 1], n))
        self.f = np.arange(n) % 4
        self.hand = np.arange(n) < 36
        self.v["h"][28:] = 0
        self.v["B"][28:] = 0

    def simulate(self, y, v):
        cache = refits(self.x, y, self.f, v["h"] != 0, self.hand)
        return nested(cache, v, self.f, self.hand, y, budget=7)

    def test_outer_label_change(self):
        d, weights = self.simulate(self.y, self.v)
        for k in range(4):
            held = self.f == k
            alt, refit = self.simulate(np.where(held, -self.y, self.y), self.v)
            for name in weights:
                if name.startswith(f"fold{k}_"):
                    np.testing.assert_array_equal(weights[name], refit[name])
            for name in d:
                np.testing.assert_array_equal(d[name][held], alt[name][held])

    def test_second_path_unseen(self):
        held = self.f == 1
        d, _ = self.simulate(self.y, self.v)
        b = self.v["B"].copy()
        b[held] *= -5
        alt, _ = self.simulate(self.y, dict(self.v, B=b))
        for name in d:
            if name.startswith(("SB_", "AB_")) and "_fuse_" not in name:
                np.testing.assert_array_equal(d[name][held], alt[name][held])

    def test_unavailable_never_checked(self):
        d, _ = self.simulate(self.y, self.v)
        for name, x in d.items():
            if x.dtype == bool:
                self.assertFalse(x[28:].any(), name)
                if "_fixed_" in name:
                    self.assertEqual(x.sum(), 7)

    def test_changed_mask_rejected(self):
        folds = np.repeat(np.arange(4), [67, 38, 34, 45])
        folds = np.r_[folds, np.zeros(56, int)]
        h = np.r_[np.ones(26), -np.ones(158), np.zeros(56)]
        rng = np.random.default_rng(22)
        v = dict(h=h, A=rng.normal(size=(240, 2)), B=rng.normal(size=(240, 2)))
        v["B"][184:] = 0
        hand = np.ones(len(h), bool)
        y = rng.choice([-1, 1], len(h))
        models = refits(rng.normal(size=(len(h), 2, 4)), y, folds, h != 0, hand)
        d, pars = nested(models, v, folds, hand, y)
        d.update(index=np.arange(len(h)), common=hand)
        validate(d, pars, d["index"], folds)
        d["SB_main"][0] ^= True
        with self.assertRaisesRegex(ValueError, "replay"):
            validate(d, pars, d["index"], folds)
