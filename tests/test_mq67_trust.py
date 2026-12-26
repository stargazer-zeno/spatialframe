"""Synthetic MQ67 checks. Run unittest discover -s tests -p 'test_mq67*.py'."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq67_predict import evidence, order, PART
from mq67_score import auc, weighted, paired, gate
from mq67_verify import roc


class Trust(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[6., 2., 4., 0.], [-5., -1., 2., 0.]]*3)
        self.part = np.repeat(PART, 2)
        self.hit = np.array([1, 1, 0, 1, 0, 0], bool)
        self.alt = ~self.hit

    def test_cancellation(self):
        s, _ = evidence(self.x, self.part)
        np.testing.assert_array_equal(s["I"], [0, 6]*3)
        np.testing.assert_array_equal(s["Q"], [4]*6)

    def test_body_reversal(self):
        left, _ = evidence(self.x, self.part)
        right, _ = evidence(-self.x, self.part)
        for k in left:
            np.testing.assert_array_equal(left[k], right[k])

    def test_shuffle(self):
        s, ix = evidence(self.x, self.part)
        np.testing.assert_array_equal(ix, [1, 0, 3, 2, 5, 4])
        np.testing.assert_array_equal(s["Z"], [3, 9]*3)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            evidence(self.x[:-1], self.part[:-1])
        with self.assertRaises(ValueError):
            evidence(self.x.T, self.part)
        self.x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            evidence(self.x, self.part)

    def test_ties_and_degeneracy(self):
        self.assertIsNone(auc(np.arange(4), np.ones(4, bool)))
        self.assertEqual(auc(self.hit.astype(float), self.hit), 1.)
        self.assertEqual(auc(np.ones(6), self.hit), .5)
        self.assertEqual(auc(-self.hit.astype(float), self.hit), 0.)

    def test_explicit_replicates(self):
        v = np.array([1., 1., 1., -2., .2, 2.])
        idx = order(v, np.arange(6)[::-1])
        freq = np.array([[0, 1, 2, 3, 0, 1], [1, 1, 1, 1, 1, 1], [4, 0, 0, 0, 0, 0]])
        out = weighted(v, idx, self.hit, self.alt, freq)
        for w, col in zip(freq, out.T):
            rows = np.repeat(idx, w[idx])
            n = len(rows)*3//4
            np.testing.assert_allclose(col, [roc(v[rows], self.hit[rows]),
                self.hit[rows[:n]].mean(), self.hit[rows[:n]].sum()+self.alt[rows[n:]].sum()])

    def test_paired_identity(self):
        v = self.x[:, 0]
        bank = dict(scores=np.tile(v, (6, 1)), ranking=np.tile(np.argsort(-v), (6, 1)),
                    linked=np.arange(6)//2)
        z = paired(bank, self.hit, self.hit, 501)
        for result in z.values():
            self.assertEqual(result["ci"], [0., 0.])
        self.assertLess(z["auc"]["draws"], 501)

    def test_decision(self):
        stats = {k: dict(auc=dict.fromkeys(["all", *PART], .9 if k == "I" else .7)) for k in "IQPMZR"}
        ci = {k: dict(ci=[1., 2.]) for k in ("auc", "retained", "route", "route_vs_base")}
        self.assertTrue(gate(stats, ci, dict(I=6, B=6))["usable"])
        self.assertFalse(gate(stats, ci, dict(I=5, B=6))["usable"])
        ci["route"]["ci"][0] = 0.
        self.assertEqual(gate(stats, ci, dict(I=6, B=6)), dict(reliable=True, usable=False))
        stats["M"]["auc"]["leg"] = .95
        self.assertFalse(gate(stats, ci, dict(I=6, B=6))["reliable"])
