"""Synthetic coverage and optimization checks for mq71. Run unittest discover -s tests."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq71_agent import (objective, routing, soft_quota, readout, pose, deploy, fit, LEARN)
from mq71_data import geometry, shift
from mq71_score import decompose, compare
from mq71_verify import scalar


class Grasp(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(847)
        p = self.r.uniform(1, 10, size=(133, 3))
        p[:, 2] = .75
        self.pts = p

    def test_matching_and_degenerate(self):
        p = self.pts
        p[96, 2] = .49
        p[121] = p[122]
        v, n = geometry(p, [12, 11], 1)
        self.assertEqual(n, 2)
        np.testing.assert_allclose(v, scalar(p, [12, 11], 1)[1], atol=1e-12)
        p[125, 0] = 12
        v, n = geometry(p, [12, 11], 1)
        self.assertEqual(n, 1)
        self.assertFalse(v.any())

    def test_direction(self):
        p = self.pts
        for i in range(96, 112, 4):
            p[i:i+4, :2] = [[0, 3], [1, 3], [2, 3], [3, 3]]
            p[i+21:i+25, :2] = [[0, 0], [1, 0], [1, 1], [0, 1]]
        v = geometry(p, [10, 10], 1)[0]
        np.testing.assert_allclose(v, [2/3, 0, .25])
        np.testing.assert_allclose(geometry(p, [10, 10], -1)[0], -v)

    def test_shift(self):
        ix = shift(np.array(list("abbabbc")), np.array([1, 1, 1, 1, 1, 0, 1], bool))
        self.assertEqual(ix[0], 3)
        self.assertEqual(set(ix[1:5]), {1, 2, 4, 0})
        self.assertEqual(ix[5:].tolist(), [5, 6])

    def test_fixed_mass(self):
        s = self.r.normal(size=37)
        p = soft_quota(s, 12)
        self.assertAlmostEqual(p.sum(), 12, places=10)
        np.testing.assert_allclose(p, soft_quota(s+50, 12))
        self.assertEqual(np.argmax(p), np.argmax(s))

    def test_gradients(self):
        n = 20
        args = (*self.r.normal(size=(2, n)), self.r.uniform(-1, 1, size=(n, 3)),
                self.r.choice([-1, 1], n), 13)
        w = self.r.normal(size=15)
        for ce in (True, False):
            analytic = objective(w, args, ce)[1]
            steps = np.eye(15)*1e-5
            numeric = [(objective(w+d, args, ce)[0]-objective(w-d, args, ce)[0])/2e-5
                       for d in steps]
            np.testing.assert_allclose(analytic, numeric, atol=1e-8)

    def test_anonymous_order(self):
        u = self.r.normal(size=10)
        g = pose(self.r.normal(size=(10, 3)), "J")
        np.testing.assert_allclose(readout(u, g), -readout(-u, -g))
        np.testing.assert_allclose(routing(u, g), routing(-u, -g))

    def test_observation_access(self):
        n = 84
        bank = dict(screen=self.r.normal(size=(n, 2)), h=self.r.choice([-1, 1], n),
                    j=self.r.integers(2, size=n), single=np.zeros(n), direct=np.zeros((n, 2)))
        g = dict(valid=np.arange(n) < 69, features=self.r.normal(size=(n, 3)), perm=np.arange(n))
        labeled = dict(bank, y=self.r.choice([-1, 1], n), ref=bank["h"])
        params = {k: fit(labeled, g, k)[0] for k in LEARN}
        self.assertNotEqual(np.linalg.norm(params["J"][8:]), 0)
        self.assertFalse(params["E"][8:].any())
        with self.assertRaises(ValueError):
            deploy(labeled, g, "hash", "J", params)
        p, reads = deploy(bank, g, "hash", "J", params)
        r, c = deploy(bank, g, "hash", "R", params)
        self.assertEqual(reads.sum(), 146)
        np.testing.assert_array_equal(reads[69:], c[69:])
        np.testing.assert_array_equal(p[69:], r[69:])
        never = np.flatnonzero(~reads[:, 1])
        bank["screen"][never, 1-bank["j"][never]] = np.nan
        bank["direct"][:] = np.nan
        new, after = deploy(bank, g, "hash", "J", params)
        np.testing.assert_array_equal(p, new)
        np.testing.assert_array_equal(after, reads)

    def test_attribution_and_empty_resample(self):
        s = {k: {"all": n} for k, n in zip("RQLJ", (10, 11, 12, 15))}
        self.assertEqual(decompose(s), dict(request=2., readout=3.))
        y = np.array([1, -1, 1])
        z = compare(y, -y, y, np.array([1, 1, 0], bool),
                    (np.array([0, 0, 1]), np.array([[1, 1], [0, 2]])))
        self.assertEqual((z["draws"], z["ci"]), (1, [100., 100.]))
