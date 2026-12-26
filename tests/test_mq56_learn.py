"""Synthetic MQ56 readout tests. No MirrorQA images or labels required.

python -B -m unittest discover -s tests -p 'test_mq56*.py' -v
"""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq56_input import margins
from mq56_heads import ARMS, aux, cross, deploy, fit, roll, split
from mq56_score import paired, passed, section
from mq56_verify import solve, stack


def example():
    n = 32
    rng = np.random.default_rng(56)
    ids = np.arange(n)
    t = rng.choice([-1, 1], n)
    x = rng.normal(size=(n, 2, 2, 20))
    x[:, 0, 0, 0] += t
    h = rng.choice([-1, 1], n)
    return dict(x=x, m=rng.normal(size=(n, 2, 2)), h=h, BBh=np.ones(n), ids=ids, fold=ids % 4,
                valid=np.ones(n, bool), group=ids, linked=ids, match=ids != 3,
                part=np.where(ids < 16, "hand", "leg")), t*h


class Inputs(unittest.TestCase):
    def test_orientation(self):
        v = np.zeros((4, 2, 4, 10))
        v[:, 0, 0, 8:] = 2.
        v[:, 0, 1, 6:8] = 4.
        self.assertTrue(np.allclose(margins(v)[:, 0, 0], 3))
        self.assertTrue(np.allclose(margins(v[:, :, [1, 0, 3, 2]]), -margins(v)))

    def test_permutation(self):
        d, _ = example()
        order = roll(d["part"], d["group"], d["ids"], d["match"])
        self.assertEqual(order[3], 3)
        np.testing.assert_equal(order == d["ids"], ~d["match"])
        np.testing.assert_equal(d["part"][order], d["part"])
        with self.assertRaises(ValueError):
            roll(d["part"], np.zeros(32), d["ids"], d["match"])

    def test_main_effect_cancellation(self):
        v = np.array([[[4., 9.], [7., 12.]]])
        def interaction(x):
            return aux(x, "joint", np.array([0]), np.array([True]))
        self.assertEqual(interaction(v)[0], 0)
        v[0, 0, 0] += 6
        self.assertEqual(interaction(v)[0], 3)
        self.assertEqual(aux(v, "joint", np.array([0]), np.array([False]))[0], 10)

    def test_heldout_leak_guard(self):
        d, _ = example()
        d["linked"][2] = d["linked"][1]
        with self.assertRaises(ValueError):
            split(d, 1)

    def test_single_condition_only(self):
        d, _ = example()
        with self.assertRaises(ValueError):
            deploy(d["x"], d["m"], {})


class Fit(unittest.TestCase):
    def test_alternate_solver(self):
        d, y = example()
        x, m, t = d["x"], d["m"], d["h"]*y
        heads, penalty, perm = fit(x, m, t, d["match"], d["part"], d["group"], d["ids"])
        views = [np.column_stack([x[:, q, p], np.tanh(.5*m[:, q, p])])
                 for q, p in ((0, 0), (1, 0), (0, 1), (1, 1))]
        for k in ARMS:
            design = stack(views, d["valid"], k, d["match"], perm)
            n = len(design)//len(t)
            expected = solve(design[:, :-1], np.tile(t, n)-design[:, -1], penalty*n)
            np.testing.assert_allclose(heads[k], expected, atol=1e-10)

    def test_holdout_substitution(self):
        d, y = example()
        _, scores, weights, _ = cross(d, y)
        rows = d["fold"] == 2
        y[rows] *= -1
        d["x"][rows, 1] *= -500
        d["x"][rows, 0, 1] = 0
        d["m"][rows, 1] *= 1e5
        d["m"][rows, 0, 1] = 10
        _, current, other, _ = cross(d, y)
        for k in ARMS:
            np.testing.assert_equal(weights["2_"+k], other["2_"+k])
            np.testing.assert_equal(scores[k][rows], current[k][rows])

    def test_fallback(self):
        d, y = example()
        d["valid"][-2:] = False
        d["h"][-2:] = 0
        d["BBh"][-2:] = [-1, 1]
        d["x"], d["m"] = d["x"][:-2], d["m"][:-2]
        pred, _, _, _ = cross(d, y)
        for k in pred:
            np.testing.assert_equal(pred[k][-2:], [-1, 1])

    def test_order_equivariance(self):
        d, y = example()
        pred, scores, _, _ = cross(d, y)
        d["x"] *= -1
        d["m"] *= -1
        d["h"] *= -1
        new, r, _, _ = cross(d, y)
        for k in ARMS:
            np.testing.assert_equal(pred[k], new[k])
            np.testing.assert_allclose(scores[k], -r[k], atol=1e-10)

    def test_not_a_duplicate(self):
        d, y = example()
        p, scores, _, _ = cross(d, y)
        np.testing.assert_equal(p["plain"], p["repeat"])
        self.assertFalse(np.allclose(scores["joint"], scores["plain"]))


class Evaluation(unittest.TestCase):
    def test_strict_gate(self):
        n = 6
        g = np.arange(n)
        pred = {k: -np.ones(n) for k in (*ARMS, "BBh", "raw")}
        pred["joint"] *= -1
        r = section(pred, np.ones(n), g, g, g >= 0)
        self.assertTrue(passed(r))
        r["gaps"]["plain"]["ci"][0] = 0
        self.assertFalse(passed(r))
        r["gaps"]["plain"]["ci"][0] = 1
        r["correct"]["position"] = n
        self.assertFalse(passed(r))

    def test_macro_weights(self):
        pred = dict(joint=np.array([1, 1, 1, -1, 1]), raw=np.ones(5))
        g = np.array([0, 0, 0, 1, 1])
        pairs = np.array([[0, 1, 5], [0, 2, 5], [3, 4, 9]])
        r = paired(pairs, pred, np.ones(5), g, g)
        self.assertEqual(r["rates"]["joint"], .5)
        self.assertEqual(r["rates"]["raw"], 1.)


if __name__ == "__main__":
    unittest.main()
