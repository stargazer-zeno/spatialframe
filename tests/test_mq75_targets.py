"""Test MQ75 data isolation, interventions, gradient and decision rules.

Use python -B -m unittest discover -s tests -p 'test_mq75*.py' on synthetic arrays.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mq75_data import features, guard, label, split
from mq75_fit import ARMS, cycle, design, objective


class Contacts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.random((7, 2, 2, 6))
        self.y = np.array([[1, -1], [-1, 1], [1, 0], [-1, 0], [1, -1], [1, -1], [-1, 1]])
        self.w = rng.normal(size=6) * .4
        self.data = design(self.x, self.y, 2)

    def test_join_independent_of_side(self):
        hand = [{"in_contact_object": j, "name": "same"} for j in [3, 1]]
        self.assertEqual(label(hand, {"id": 1}), 1)
        self.assertEqual(label(hand[::-1], {"id": 1}), -1)
        for k in [1, 3]:
            with self.assertRaises(ValueError):
                label(hand[:1] * 2, {"id": k})

    def test_participants_and_duplicates(self):
        ids = np.repeat(np.arange(28), 3)
        g, fold = split(ids)
        for k in range(4):
            self.assertEqual(len(set(g[fold == k])), 7)
            self.assertFalse(set(g[fold == k]) & set(g[fold != k]))
        seen = {}
        guard(seen, "mask", 1)
        guard(seen, "mask", 1)
        with self.assertRaises(ValueError):
            guard(seen, "mask", 2)

    def test_empty_mask(self):
        self.assertEqual(features(10, np.array([]))[2:], [0.] * 4)
        self.assertEqual(features(10, np.array([0, 3, 7, 10]))[3:5], [.5, 1.])

    def test_shuffle_keeps_candidate_columns(self):
        perm = cycle(5, 2)
        self.assertFalse(np.any(perm == np.arange(5)))
        np.testing.assert_array_equal(np.sort(perm), np.arange(5))
        z, shuffled = self.data[3:]
        np.testing.assert_equal(z.reshape(5, 2, 6)[perm], shuffled.reshape(5, 2, 6))

    def test_literal_removal(self):
        _, _, u, z, _ = self.data
        idx = 0
        for x, y in zip(self.x, self.y):
            if y[1] == 0:
                continue
            base = y * ((x[:, 1] - x[:, 0]) @ self.w)
            for j in range(2):
                cut = x.copy()
                cut[:, j, 2:] = 0.
                delta = base - y * ((cut[:, 1] - cut[:, 0]) @ self.w)
                t = list(y).index(2 * j - 1)
                self.assertAlmostEqual(delta[t], u[idx] @ self.w)
                self.assertAlmostEqual(delta[1-t], -z[idx] @ self.w)
                idx += 1

    def test_gradients(self):
        eps = 1e-6
        for arm in ARMS:
            def loss(w):
                return objective(w, self.data, arm)[0]
            numerical = [(loss(self.w + d) - loss(self.w - d)) / (2 * eps)
                         for d in np.eye(6) * eps]
            np.testing.assert_allclose(objective(self.w, self.data, arm)[1], numerical, atol=1e-7)
        np.testing.assert_allclose(objective(np.zeros(6), self.data, "I")[1],
                                   objective(np.zeros(6), self.data, "X")[1], atol=1e-12)

    def test_no_padding_or_order_signal(self):
        x = self.x.copy()
        x[self.y == 0] = -1e6
        for args in [(x[:, :, ::-1], -self.y), (x[:, ::-1], self.y[:, ::-1])]:
            xx, yy = (a.copy() for a in args)
            # Keep singles in their original slot.
            xx[self.y[:, 1] == 0] = x[self.y[:, 1] == 0]
            yy[self.y[:, 1] == 0] = self.y[self.y[:, 1] == 0]
            for arm in ARMS:
                a, ga = objective(self.w, self.data, arm)
                b, gb = objective(self.w, design(xx, yy, 2), arm)
                self.assertAlmostEqual(a, b)
                np.testing.assert_allclose(ga, gb, atol=1e-13)

    def test_pair_cancellation(self):
        d = np.array([10., -2.])
        self.assertLess(np.logaddexp(0, -d.sum()), .001)
        self.assertGreater(np.logaddexp(0, -d).sum(), 2.)
