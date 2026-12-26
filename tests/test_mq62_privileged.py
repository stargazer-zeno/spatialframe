"""Synthetic tests for MQ62. Run unittest discover -s tests -p 'test_mq62*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq62_extract import direct, projection
from mq62_fit import METHODS, train_heads, normalize, permute, smoother, reduced
from mq62_score import gate
from mq62_predict import predict
from mq62_verify import rank_target, target_votes


class Privileged(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261226)
        self.x = rng.normal(size=(18, 7))
        self.tag = rng.normal(size=(18, 2, 7))
        self.m = rng.normal(size=18)
        self.y = np.tile([-1, 1], 9)
        self.h = np.tile([-1, -1, 1], 6)
        self.photo = np.array([f"photo{i}" for i in range(18)])
        self.t = self.h*self.y

    def heads(self, tag=None):
        return train_heads(self.x, self.tag if tag is None else tag, self.m, self.y, self.h, self.h,
                           self.photo)[0]

    def test_direct(self):
        s = np.zeros((3, 2, 10))
        s[0, 0, 1] = 3.
        s[1, 1, 1] = 3.
        np.testing.assert_array_equal(direct(s), [1, -1, 0])

    def test_projection(self):
        w = np.eye(7)
        self.assertEqual(projection(self.tag, w, self.tag), 0)
        with self.assertRaises(ValueError):
            projection(self.tag, w, self.tag[:, ::-1])

    def test_block_normalization(self):
        z, mu, a = normalize(self.x)
        self.assertAlmostEqual(np.sum(z**2)/len(z), 1.)
        np.testing.assert_allclose(z*a+mu, self.x)
        with self.assertRaises(ValueError):
            normalize(np.zeros((3, 3)))

    def test_shift(self):
        p = permute(self.t, self.photo)
        np.testing.assert_array_equal(self.t[p], self.t)
        self.assertFalse((p == np.arange(len(p))).any())
        np.testing.assert_array_equal(np.sort(p), np.arange(len(p)))
        self.assertEqual(self.photo[p[0]], sorted(self.photo[self.t == self.t[0]])[1])

    def test_reject_ambiguous_shift(self):
        with self.assertRaises(ValueError):
            permute(self.t, np.array(["same"]*len(self.t)))
        with self.assertRaises(ValueError):
            permute(np.array([1, -1, -1]), self.photo[:3])

    def test_primal_rank_one(self):
        x = normalize(self.x)[0]
        d = normalize(self.tag[:, 0]-self.tag[:, 1])[0]
        z = np.column_stack([self.t, d])
        a = np.vstack([x, np.eye(x.shape[1])])
        b = np.vstack([z, np.zeros((x.shape[1], z.shape[1]))])
        q, r = np.linalg.qr(a)
        u, s, v = np.linalg.svd(q.T @ b, full_matrices=False)
        w = np.linalg.solve(r, u[:, 0]*s[0]*v[0, 0])
        np.testing.assert_allclose(self.heads()["K"], w, atol=1e-10)

    def test_independent_projection(self):
        x = normalize(self.x)[0]
        inv, root = smoother(x)
        z = normalize(self.tag.mean(1))[0]
        actual, _ = reduced(self.t, z, root)
        other, _ = rank_target(np.eye(len(x))-inv, z @ z.T+np.outer(self.t, self.t), self.t)
        np.testing.assert_allclose(actual, other, atol=1e-10)

    def test_without_rank_constraint(self):
        x = normalize(self.x)[0]
        aux = normalize(self.tag.mean(1))[0]
        ordinary = np.linalg.solve(x.T @ x+np.eye(x.shape[1]), x.T @ np.column_stack([self.t, aux]))
        p = self.heads()
        np.testing.assert_allclose(p["A"], ordinary[:, 0], atol=1e-10)
        np.testing.assert_allclose(p["J"], p["A"])
        self.assertGreater(np.linalg.norm(p["K"]-ordinary[:, 0]), 1e-5)

    def test_channel_order(self):
        a = self.heads()
        b = self.heads(self.tag[:, ::-1])
        for k in METHODS:
            np.testing.assert_allclose(a[k], b[k], atol=1e-10)

    def test_distinct_teacher(self):
        a = self.heads()
        b = self.heads(self.tag[::-1])
        for k in ("A", "J", "Y", "S"):
            np.testing.assert_allclose(a[k], b[k])
        self.assertGreater(np.linalg.norm(a["K"]-b["K"]), 1e-5)

    def test_routing(self):
        state = np.tile([3, 3, -1, 1, 2, 0], 3)
        h = np.tile([-1, 1, 0, 0, 0, 0], 3)
        z = np.zeros((18, 2, 10))
        p = predict(self.tag, z, self.heads(), h, state)
        q = target_votes(dict(h=h, state=state), self.heads(), self.tag, z)
        for k in METHODS:
            np.testing.assert_array_equal(p[k], q[k])
            np.testing.assert_array_equal(p[k][h == 0], np.tile([-1, 1, 0, 0], 3))

    def test_bad_order(self):
        with self.assertRaises(ValueError):
            predict(self.tag, np.zeros((18, 2, 10)), self.heads(), self.h, np.zeros(18))

    def test_gate(self):
        d = {k: dict(ci=[.1, 1.2]) for k in ("A", "Y", "J", "Q", "N", "S", "B")}
        scores = {k: dict(correct=150) for k in ("K", "BBh", "Fstar")}
        result = dict(counts=dict(all=scores), gaps=dict(all=d), M=dict(all=dict(mean=149.75)))
        self.assertTrue(gate(result))
        d["Q"]["ci"][0] = 0.
        self.assertFalse(gate(result))
