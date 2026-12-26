"""Synthetic tests for MQ35. Run unittest discover -s tests -p 'test_mq35*.py'."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq35_swap import grid, policies, edges, pool, heads
from mq35_measure import score, decision
from mq35_run import run


def diag(x):
    return np.sign(np.diagonal(x, axis1=1, axis2=2)).astype(np.int8)


def predict(m):
    a = diag(m)
    return policies(m, m, dict(M=a, SA=a, BBh=np.ones_like(a), H=np.ones_like(a)))


class GridTests(unittest.TestCase):
    def setUp(self):
        self.h = np.array([1, -1, 0])
        self.s = np.array([[1., -3.], [3., 2.], [6., -4.]])
        self.b = np.array([[-2., 4.], [-2., -1.], [0., 0.]])
        self.w = np.tile(np.array([[1., 1., 0.], [1., 1., -2.],
                                   [.5, 1., 3.], [1., 0., -4.]]), (3, 1, 1))
        self.m = grid(self.s, self.b, self.h, self.w)

    def test_orientation(self):
        np.testing.assert_array_equal(self.m[0, 0], [-1, 5, -5, 1])
        np.testing.assert_array_equal(self.m[0, :, 1], [5, 3, 7.5, -3])

    def test_oof(self):
        w = {f"fold{k}_M": self.w[0]+k for k in range(4)}
        f = np.array([2, 1, 2])
        before = heads(w, "M", f)
        w["fold1_M"] += 1
        after = heads(w, "M", f)
        self.assertEqual((before != after).any((1, 2)).tolist(), [False, True, False])
        with self.assertRaises(ValueError):
            heads(w, "M", np.array([-1]))

    def test_no_pair(self):
        self.assertTrue((self.m[2] == 1).all())
        self.assertTrue(all((v[2] == 1).all() for v in predict(self.m).values()))

    def test_invalid_number(self):
        self.b[0, 0] = np.nan
        with self.assertRaises(ValueError):
            grid(self.s, self.b, self.h, self.w)

    def test_wrong_baseline(self):
        with self.assertRaises(ValueError):
            policies(self.m, self.m, dict(M=-diag(self.m), SA=diag(self.m), H=diag(self.m),
                                         BBh=diag(self.m)))

    def test_exact_observation_budget(self):
        before = predict(self.m)
        for col in (1, 2, 3):
            m = self.m.copy()
            m[:, :, col] += 10000
            after = predict(m)
            keys = ["M", "shared_color", "shared_all", "SA"]
            if col != 1:
                keys += ["color", "SA_high"]
            if col != 2:
                keys += ["option", "SA_low"]
            for key in keys:
                np.testing.assert_array_equal(before[key][:, 0], after[key][:, 0])

    def test_pool_before_sign(self):
        v = np.array([[6., -4., -10., -2.]])
        np.testing.assert_equal(pool(v, 1), [[1., 1., -6., -6.]])
        np.testing.assert_equal(pool(v, 2), [[-2., -3., -2., -3.]])
        p = predict(np.tile(v[:, None], (1, 4, 1)))
        np.testing.assert_equal(p["color"], [[1, 1, -1, -1]])
        np.testing.assert_equal(p["shared_color"], np.sign(v))

    def test_hits_and_costs(self):
        p = dict(predict(self.m), grid=self.m, h=self.h)
        z = score(p, np.ones(3), np.arange(3))
        r = z["methods"]
        self.assertEqual((r["color"]["low"], r["color"]["high"]), (4, 4))
        self.assertEqual((r["option"]["low"], r["option"]["high"]), (6, 2))
        self.assertEqual(r["color"]["mean"], (p["color"] == 1).sum()/4)
        self.assertFalse(z["upgrade"])

    def test_invalid_fallback(self):
        p = dict(predict(self.m), grid=self.m, h=self.h)
        p["color"][2, 0] = -1
        with self.assertRaises(ValueError):
            score(p, np.ones(3), np.arange(3))


class Mechanism(unittest.TestCase):
    def test_four_paths(self):
        # Build one changed color edge per row, plus a cancellation and a constant.
        m = np.ones((5, 4, 4))
        m[:3, 1, 1] = -1
        m[0, 0, 1] = -1
        m[1, 1, 0] = -1
        m[3, 0, 1] = -1
        r = edges(m, np.ones(5), "color")
        self.assertEqual(r["changed_edges"], dict(input_only=1, head_only=1, mixed=1, neither=0))
        self.assertEqual(r["unchanged_edges"]["mixed"], 1)
        self.assertEqual(r["changed_questions"], 3)

    def test_question_level_union(self):
        m = np.ones((2, 4, 4))
        m[:, :, 1::2] = -1
        r = edges(m, np.array([1, 0]), "color")
        self.assertEqual((r["changed"], r["changed_questions"]), (2, 1))
        self.assertEqual(edges(m, np.ones(2), "option")["changed"], 0)

    def test_mixed_is_not_dominance(self):
        def result(k):
            d = dict(changed=4, changed_edges=dict(input_only=k, head_only=0))
            return dict(diagnostics=dict(color=d), upgrade=k > 2)
        x = decision(dict(q4=result(3), q8=result(2)))
        self.assertFalse(x["upgrade"])
        self.assertEqual(x["priority"], "mixed_or_inconclusive")

    @patch("mq35_run.labels")
    @patch("mq35_run.check", side_effect=ValueError("changed archive"))
    def test_drift_blocks_labels(self, check, labels):
        with self.assertRaises(ValueError):
            run(*([None]*6))
        labels.assert_not_called()
