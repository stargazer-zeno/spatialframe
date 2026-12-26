"""Synthetic invariants for MQ41. Run unittest discover -s tests -p 'test_mq41*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq25_heads import affine
from mq28_heads import PENALTY, ridge
from mq40_split import linear, joint
from mq41_heads import ARMS, weights, base, calibrator, experiment, first
from mq41_fit import validate, split
from mq41_score import changes
from mq41_offset import decompose, summarize


class Prior(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(41)
        self.y = np.tile([-1, 1, -1, 1, 1, 1, -1, 1], 4)
        self.f = np.repeat(np.arange(4), 8)
        self.x = r.normal(size=(32, 2, 6))
        self.use = np.ones(32, bool)
        h = np.tile([1, -1, 1, -1, 0, 0, -1, 1], 4)
        u = r.normal(size=(32, 2))
        u[h == 0] = 0
        self.marker = np.arange(32), r.normal(size=(32, 2)), u, h

    def test_mass(self):
        for mode, mass in (("L", 1/3), ("B", .5), ("R", 2/3)):
            w = weights(self.y, mode)
            self.assertAlmostEqual(w.sum(), len(self.y))
            self.assertAlmostEqual(w[self.y == 1].sum()/w.sum(), mass)
        for y in (np.ones(3), np.array([1, 0, -1])):
            with self.assertRaises(ValueError):
                weights(y, "N")

    def test_original_and_centered(self):
        for fn, x, old in ((base, self.x, affine(self.x, self.y[:, None])[:, 0]),
                           (calibrator, self.x[:, 0], ridge(self.x[:, 0], self.y))):
            np.testing.assert_allclose(fn(x, self.y, "N"), old, atol=1e-10)
            old[-1] -= self.y.mean()
            np.testing.assert_allclose(fn(x, self.y, "C"), old, atol=1e-10)

    def test_primal_weighted_normal_equations(self):
        x, y = self.x, self.y
        n = len(y)
        reg = 2*x.mean(1).var(0).sum()
        for mode in "BLR":
            w = weights(y, mode)
            for z, t, mass, penalty, got in (
                    (x.reshape(2*n, -1), y.repeat(2), w.repeat(2), np.full(6, reg), base(x, y, mode)),
                    (x[:, 0], y, w, PENALTY*n*x[:, 0].var(0), calibrator(x[:, 0], y, mode))):
                design = np.c_[z, np.ones(len(z))]
                lhs = design.T @ (mass[:, None]*design)+np.diag(np.r_[penalty, 0])
                wanted = np.linalg.solve(lhs, design.T @ (mass*t))
                np.testing.assert_allclose(got, wanted, atol=1e-10)

    def test_side_reversal(self):
        for x, fn in ((self.x, base), (self.x[:, 0], calibrator)):
            np.testing.assert_allclose(fn(x, self.y, "L"), -fn(x, -self.y, "R"), atol=1e-10)

    def test_fold_isolation(self):
        def get(y):
            return first(self.x, y, self.f, self.use, self.marker[0], "R")[0]
        other = self.y.copy()
        other[self.f < 2] *= -1
        np.testing.assert_array_equal(get(self.y)[0, 1], get(other)[0, 1])
        with self.assertRaises(ValueError):
            split(dict(hold0=[np.array([True, False])], hold=np.array([1, 0]),
                       groups=np.array([1, 1]), index=np.arange(2)), "hold0")

    def test_decisions_and_fallback(self):
        s, _ = linear(self.x, self.y, self.f, self.use, self.marker[0])
        old, _ = joint(s, self.y, self.f, self.use, self.marker)
        def predict(y):
            return experiment(self.x, y, self.f, self.use, self.marker)[0]
        m = predict(self.y)
        validate(m, old, self.marker[-1])
        other = self.y.copy()
        other[self.f == 3] *= -1
        np.testing.assert_array_equal(m[:, :, self.f == 3], predict(other)[:, :, self.f == 3])
        m[ARMS.index("BB"), 1, 4, 0] += .1
        with self.assertRaises(ValueError):
            validate(m, old, self.marker[-1])

    def test_ties_count_as_changes(self):
        a = np.array([[-1, -1, 1, 0.]])
        b = np.array([[1, -1, 0, 1.]])
        c = changes(a, b, np.ones(1))
        self.assertEqual((c["flip"], c["net"], c["left_to_right"]), (.75, .25, 1))

    def test_offset_and_slope(self):
        z = np.array([[1.], [3.]])
        x = np.array([[1.8], [2.2]])
        for params, expected in (([[1, -3], [1, -2], [1, -1]], "offset"),
                                 ([[-1, 2], [1, -2], [1, -2]], "slope")):
            v = decompose(z, x, np.array(params))
            stats = summarize([np.repeat(v[:, :, None], 4, axis=2)])
            self.assertEqual(stats["all_four"], 2)
            self.assertEqual(stats[expected]["jaccard"], 1.)
