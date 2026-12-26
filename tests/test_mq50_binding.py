"""MQ50 synthetic checks. Run unittest discover -s tests -p 'test_mq50*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq50_loss import ARMS, edges, relation_links, solve, contrast, predict
from mq50_fit import split_train
from mq50_score import validate, gate, report_gap, score_pairs


class Matched(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1, 2], [2, 1], [-3, 1], [-2, 3], [-2, 2], [1, 4.]], float)
        self.h = np.array([1, 1, -1, -1, 1, 1])
        self.y = np.array([1, -1, 1, -1, -1, 1])
        self.q = np.array([1, 1, 1, 1, 2, 2])
        self.ids = np.arange(6)

    def links(self):
        return relation_links(self.q, self.ids, self.ids, self.y*self.h, self.h)

    def test_factorial(self):
        a = self.links()
        self.assertEqual(a["all_pairs"].shape, (7, 3))
        self.assertEqual(a["change"].tolist(), [[0, 1, 0], [2, 3, 0], [4, 5, 1]])
        self.assertEqual(a["preserve"].tolist(), [[0, 3, 0], [1, 2, 0]])

    def test_no_duplicate_source(self):
        src = self.ids.copy()
        src[0] = src[1]
        pics = self.ids.copy()
        pics[1] = pics[2]
        result = edges(self.q, pics, src)
        self.assertEqual(len(result), 5)
        self.assertEqual(edges(self.ids, pics, src).shape, (0, 3))

    def test_scalar_objective_gradient(self):
        weights, _ = solve(self.x, self.y, self.h, self.q, self.ids, self.ids)
        e = self.links()
        scale = np.sqrt(np.mean(self.x**2, axis=0))
        def loss(w, degree):
            err = self.x @ (w/scale)-self.y*self.h
            cost = .5*np.mean(err**2)+.1*(w@w)
            for k in ["change", "preserve"]:
                vals = {}
                for i, j, q in e[k]:
                    v = err[i]**2+err[j]**2 if degree else (err[i]-err[j])**2
                    vals.setdefault(q, []).append(.5*v)
                cost += .25*np.mean([np.mean(v) for v in vals.values()])
            return cost
        for key in ("paired", "degree"):
            w = weights[key]*scale
            for delta in np.eye(2)*1e-5:
                self.assertAlmostEqual(loss(w+delta,key=="degree"), loss(w-delta,key=="degree"), places=10)
        self.assertGreater(np.linalg.norm(weights["paired"]-weights["degree"]), .001)

    def test_no_pairs_reverts_to_point(self):
        fit, _ = solve(self.x, self.y, self.h, self.ids, self.ids, self.ids)
        for k in ARMS:
            np.testing.assert_allclose(fit[k], fit["point"])

    def test_no_leakage(self):
        tr, te = np.arange(4), np.arange(4, 6)
        p = lambda: split_train(self.x, self.y, self.h, self.q, self.ids, self.ids, tr, te, self.y)
        a, _ = p()
        self.y[te] *= -1
        b, _ = p()
        for k in ARMS:
            np.testing.assert_equal(a[k], b[k])
        self.q[5] = self.q[0]
        with self.assertRaises(ValueError):
            p()

    def test_group_equivariance_and_missing(self):
        s = np.random.default_rng(0).normal(size=(6, 2, 10))
        z = contrast(s)
        np.testing.assert_allclose(contrast(s[:, ::-1]), -z)
        np.testing.assert_allclose(contrast(s+np.arange(2)[None, :, None]), z, atol=1e-12)
        h = self.h.copy()
        h[0] = 0
        b = {"a": np.ones(11)}
        y = predict(z, h, self.y, b)["a"]
        np.testing.assert_equal(predict(-z, -h, self.y, b)["a"], y)
        self.assertEqual(y[0], self.y[0])
        s[1, 1, 1] = np.inf
        with self.assertRaises(ValueError):
            contrast(s)

    def test_pair_weights(self):
        e = np.array([[0, 1, 2], [2, 3, 2], [4, 5, 5]])
        a = np.ones(6, bool)
        a[-1] = False
        p = score_pairs(e, self.y, self.q, {"paired": a, "point": ~a})
        self.assertAlmostEqual(p["rates"]["paired"], .5)
        self.assertEqual(p["groups"], 2)
        self.assertFalse(gate({"all":{"pairs":{"change":{"n":0},"keep":{"groups":2}}}}))

    def test_empty_archive_rejected(self):
        with patch("mq50_score.load", return_value={"external": None}), self.assertRaises(ValueError):
            validate(Path("."))

    def test_pose_has_no_side_or_answer_dependency(self):
        from mq50_fit import pose_order
        p = dict(person=4, left=1, photo="im", points=[[1, 2], [4, 3]])
        r = dict(person=4, photo="im", arms=[dict(wrist=a) for a in p["points"]])
        with patch("mq50_fit.verify"), patch("mq50_fit.checked", return_value=[p]):
            np.testing.assert_equal(pose_order(Path("."), "main", [r]), [-1])
            r["photo"] = "other"
            with self.assertRaises(ValueError):
                pose_order(Path("."), "main", [r])

    def test_weight_mass(self):
        from mq50_mass import concentration
        empty = np.empty((0, 3), int)
        r = concentration(4, dict(change=empty, preserve=empty))
        self.assertEqual(r["inverse_sum_sq"], 4)
        self.assertEqual(r["endpoint_mass"], 0)
        r = concentration(4, dict(change=np.array([[0, 1, 0]]), preserve=empty))
        self.assertAlmostEqual(r["endpoint_mass"], .625)
        self.assertEqual(r["max_relative"], 1.25)
