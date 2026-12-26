"""MQ52 synthetic controls. Run unittest discover -s tests -p 'test_mq52*.py'."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq52_inputs import controls, donor
from mq52_pilot import compare, inspect_positions
from mq52_review import diagnostics, summarize
from mq52_check import fraction
from mq52_readout import features, solve, apply, cross_fit


class Inputs(unittest.TestCase):
    def test_donor(self):
        txt = ["Which hand?", "which HAND!", "a", "b", "c", "d", "e", "f"]
        ids = {i: [i]*(1 if i < 6 else 2) for i in range(len(txt))}
        index = donor(0, txt, ids, list("hhhhfhhh"), [0, 0, 0, 0, 0, 1, 0, 0],
                      list("abadefgh"), list("abcaefgh"))
        self.assertEqual(index, 6)
        with self.assertRaises(ValueError):
            donor(0, txt, {0: [1], 1: [2]}, [0]*2, [0]*2, [1, 2], [1, 2])

    def test_lexical_position(self):
        q, n, w, s = controls([3, 4], [2, 3, 4], 8)
        self.assertEqual(q[0], s[1])
        self.assertEqual(q[0], [3, 4, 8])
        self.assertEqual(w[0], [2, 3, 4])
        self.assertEqual(n[0], s[0])
        self.assertEqual(n[1], w[1])
        with self.assertRaises(ValueError):
            controls([2], [2, 8], 8)

    def test_position_misalignment(self):
        pos = np.arange(4, 10)
        rope = np.zeros((3, 4, 12), dtype=int)
        rope[:, :, 4:10] = np.array([[4]*6, [4]*3+[5]*3, [4, 5, 6]*2])[:, None]
        inspect_positions(rope, pos, [2, 3])
        rope[2, 1, 5] = 4
        with self.assertRaises(ValueError):
            inspect_positions(rope, pos, [2, 3])

    def test_common_change(self):
        x = np.array([[[0., 0.], [0., 0.]], [[1., 2.], [1., 2.]], [[1., 0.], [-1., 0.]],
                      [[1., 0.], [0., 1.]]])
        np.testing.assert_array_equal(fraction(x), [0, 0, 1, .5])

    def test_reference(self):
        a = np.full((4, 2, 2), 2.)
        b = a.copy()
        b[3, 1] *= 1.25
        self.assertAlmostEqual(compare(b, a), .25)

    def test_causal_and_common_mode(self):
        slots = np.zeros((4, 2, 2))
        slots[:, 1] = [[2, 0], [1, 0], [1, 1], [1, 0]]
        m = diagnostics(slots)
        self.assertEqual(m["suffix_null"], 0)
        self.assertAlmostEqual(m["query_wrong"], np.sqrt(.5))
        self.assertEqual(m["response_cos"], 0)
        self.assertEqual(diagnostics(slots[:, ::-1]+np.arange(4)[:, None, None]), m)
        self.assertTrue(summarize([m]*14)["passed"])
        bad = {**m, "query_wrong": .001}
        self.assertFalse(summarize([bad]*3+[m]*11)["passed"])
        self.assertTrue(summarize([bad]*2+[m]*12)["passed"])
        self.assertFalse(summarize([{**m, "suffix_null": .00011}]+[m]*13)["passed"])


class Head(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.x = rng.normal(size=(16, 4, 2, 7))
        self.xy = rng.uniform(size=(16, 2, 2))
        self.h = np.tile([1, -1, -1, 1, 0], 4)
        self.y = rng.choice([-1, 1], 20)
        self.base = -self.y
        self.fold = np.arange(20)//5
        self.group = np.arange(20)
        self.ids = np.flatnonzero(self.h)

    def evaluate(self):
        return cross_fit(self.x, self.xy, self.h, self.y, self.base, self.fold, self.group, self.ids)[0]

    def test_dual_primal(self):
        x = np.array([[1., 3], [-2, 0], [0, 2]])
        y = np.array([1, -1, -1])
        beta, scale = solve(x, y)
        self.assertAlmostEqual(scale, 6)
        primal = np.linalg.solve(x.T@x+scale*np.eye(2), x.T@y)
        np.testing.assert_allclose(beta, primal)
        np.testing.assert_allclose(solve(x*20, y)[0]*20, beta)
        with self.assertRaises(ValueError):
            solve(x*0, y)

    def test_slot_invariance_and_fallback(self):
        pred = self.evaluate()
        self.h *= -1
        self.x = self.x[:, :, ::-1]
        self.xy = self.xy[:, ::-1]
        swapped = self.evaluate()
        for k, v in pred.items():
            np.testing.assert_array_equal(v, swapped[k])
            np.testing.assert_array_equal(v[~self.h.astype(bool)], self.base[self.h == 0])

    def test_never_train_on_held_out(self):
        first = self.evaluate()
        self.y[:5] *= -1
        for k, val in self.evaluate().items():
            np.testing.assert_array_equal(first[k][:5], val[:5])

    def test_no_suffix_predictor(self):
        pred = self.evaluate()
        self.x[:, 3] *= 100
        for k, val in self.evaluate().items():
            np.testing.assert_array_equal(pred[k], val)

    def test_reject_group_leak(self):
        self.group[-1] = self.group[0]
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_bad_rows(self):
        self.ids = self.ids[::-1]
        with self.assertRaises(ValueError):
            self.evaluate()
        with self.assertRaises(ValueError):
            features(self.x, self.xy+1)
        with self.assertRaises(ValueError):
            apply(self.xy[:, 0], np.zeros(16), np.ones(2))
