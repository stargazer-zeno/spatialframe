"""Synthetic tests for the MQ61 transfer pipeline. Run test_mq61*.py via unittest."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq61_data import quality
from mq61_fit import robust, learn, predict, route, features, fit, METHODS
from mq61_score import gate, effects
from mq61_verify import design, svd
from mq61_audit import constant, linked


class Transfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(77)
        self.z = rng.normal(size=(18, 2, 10))
        self.x = features(self.z)
        self.h = np.tile([-1, -1, 1], 6)
        self.y = np.tile([1, -1], 9)

    def test_direction(self):
        z = np.zeros((1, 2, 10))
        z[0, 0, 8:10] = 3.
        z[0, 1, 6:8] = 1.
        self.assertAlmostEqual(features(z)[0, -1], 2.)
        np.testing.assert_allclose(features(self.z), design(self.z))
        np.testing.assert_allclose(features(self.z[:, ::-1]), -features(self.z))

    def test_group_interior(self):
        a = np.ones((4, 1))
        h = np.array([-1, -1, -1, 1])
        v, cert = robust(a, h, h)
        self.assertAlmostEqual(cert["mass"], .5)
        self.assertAlmostEqual(v[0], 0)

    def test_group_boundary(self):
        a = np.array([[0.], [1.], [2.], [2.]])
        h = np.array([-1, -1, 1, 1])
        v, cert = robust(a, np.ones(4), h)
        self.assertLess(cert["mass"], 1e-8)
        self.assertAlmostEqual(v[0], 5/6)

    def test_missing_group(self):
        with self.assertRaises(ValueError):
            robust(self.x, self.y, np.ones(18))

    def test_svd(self):
        ref = self.h.copy()
        ref[1] *= -1
        params, cert = learn(self.x, self.y, ref, self.h)
        other = svd(self.x, self.y, self.h, ref, cert["mass"])
        for k in params:
            np.testing.assert_allclose(params[k], other[k], atol=1e-10)

    def test_equivalence(self):
        weights = learn(self.x, self.y, self.h, self.h)[0]
        np.testing.assert_allclose(weights["J"], weights["E"])
        a = predict(self.x, self.h, self.y, weights)
        b = predict(-self.x, -self.h, self.y, weights)
        for k in METHODS:
            np.testing.assert_array_equal(a[k], -b[k] if k == "Y" else b[k])

    def test_held_noun(self):
        d = dict(q4=self.z, y=self.y.copy(), ref=self.h, h=self.h, sha=np.arange(18),
                 noun=np.repeat(["a", "b", "c"], 6), conf=self.y)
        p = fit(d, "q4")[0]
        d["y"][:6] *= -1
        q = fit(d, "q4")[0]
        for k in METHODS:
            np.testing.assert_array_equal(p[k][:6], q[k][:6])
        d["sha"][0] = d["sha"][7]
        with self.assertRaises(ValueError):
            fit(d, "q4")

    def test_dense(self):
        p = [[0, 0, 0] for _ in range(133)]
        p[9] = [10, 20, .9]
        p[91:96] = [[10, 10, .6]]*5
        self.assertAlmostEqual(quality(p, (100, 100), 0), .6)
        p[91] = [100, 0, 1]
        self.assertAlmostEqual(quality(p, (100, 100), 0), .9)
        self.assertEqual(quality(p, (100, 100), 1), 0.)

    def test_route(self):
        raw = {k: np.array([1, 0]) for k in METHODS}
        states = np.array([3, -1, 1, 2, 0, 3])
        p = route(raw, states, -np.ones(len(states)))
        np.testing.assert_array_equal(p["G"], [1, -1, 1, -1, -1, 0])
        np.testing.assert_array_equal(p["P"], [1, -1, 1, -1, -1, -1])

    def test_connected_pairs(self):
        a = np.ones(4)
        b = np.array([-1, 1, 1, -1])
        out = effects(dict(G=a, F=b), a, np.array([0, 0, 1, 1]), a > 0)
        self.assertEqual(out["F"]["ci"], [50., 50.])
        self.assertEqual(out["F"]["gained"], 2)

    def test_stop(self):
        gaps = {k: dict(ci=[.1, 1]) for k in METHODS if k != "G"}
        counts = dict(G=dict(correct=3), BBh=dict(correct=2))
        x = dict(target=dict(counts=dict(all=counts), M=dict(all=dict(mean=2.9)), effects=dict(all=gaps)))
        self.assertTrue(gate(x))
        gaps["F"]["ci"][0] = 0
        self.assertFalse(gate(x))

    def test_mapping(self):
        a = np.array([-1, 1, 1, -1])
        np.testing.assert_array_equal(constant(a, np.array([0, -1, 1, 1])), [-1, 1, -1, 1])
        links = dict(change=np.array([[0, 1, 0], [2, 3, 0]]), keep=np.array([[0, 3, 1]]))
        r = linked(dict(G=np.array([-1, 1, 1, 1])), a, links)
        self.assertEqual(r["change"]["both"]["G"]["macro"], .5)
        self.assertEqual(r["keep"]["both"]["G"]["raw"], 0)
