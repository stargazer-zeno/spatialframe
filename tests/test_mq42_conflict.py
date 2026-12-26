"""Blind screening and scoring checks. Run unittest discover -s tests -p 'test_mq42*.py'."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq42_policy import allocation, choose, flags, review, screen
from mq42_run import inputs
from mq42_score import cross, matched
from mq42_stream import request, thresholds
from mq41_fit import ARMS, METHODS


class Screening(unittest.TestCase):
    def test_quota(self):
        f = np.repeat([2, 1, 0], [3, 3, 4])
        ok = np.ones(len(f), bool)
        ok[-1] = False
        self.assertEqual(allocation(f, ok, 5), {0: 2, 1: 2, 2: 1})
        with self.assertRaises(ValueError):
            allocation(f, ok, 10)

    def test_flags(self):
        s = np.array([0, 1, 1, -1])
        b = np.array([-1, 1, -1, 1])
        c, p = flags(np.arange(4) < 3, s, b, -s, b)
        self.assertEqual(c.tolist(), [False, False, True, False])
        self.assertEqual(p.tolist(), [True, True, False, False])

    def test_priorities(self):
        f = np.zeros(5, int)
        m = np.array([1., 1., .1, 2, 0.])
        b = np.array([-1, -1, .5, .2, 0.])
        d = choose(f, np.arange(5) < 4, np.ones(5), b, m, m, m, 1)
        for k, want in (("conflict", 0), ("margin", 2), ("action", 3), ("pressure", 2)):
            self.assertEqual(np.flatnonzero(d[k]).tolist(), [want])

    def test_no_peeking(self):
        rng = np.random.default_rng(42)
        d = {k: rng.normal(size=(24, 4)) for k in ("m", "b", "s", "lo", "hi")}
        d.update(group=np.repeat(np.arange(4), 6), h=np.tile([1, -1, 0], 8))
        before = screen(d, 4)
        for name in ("m", "b", "s", "lo", "hi"):
            d[name][:, 1:] *= -3
        after = screen(d, 4)
        for k in before:
            np.testing.assert_array_equal(before[k][:, 0], after[k][:, 0])
        with self.assertRaises(ValueError):
            choose(d["group"], d["h"] != 0, d["s"], d["b"], d["m"], d["lo"], d["hi"], 4)

    def test_review(self):
        m = np.array([[2., -4., 1., 4.]])
        sel = np.array([[True, False, False, False]])
        self.assertEqual(review(m, sel, 1).tolist(), [[-1, -1, 1, 1]])
        self.assertEqual(review(m, sel, 2).tolist(), [[1, -1, 1, 1]])
        with self.assertRaises(ValueError):
            review(m, sel, 3)

    def test_reconstruct_and_tamper(self):
        x = np.array([[[1.], [2.]], [[3.], [5.]]])
        b = np.array([[4., 6.], [0., 0.]])
        p = {k+"_omit0": np.array([1., 0.]) for k in ("N", "B")}
        p.update({f"{k}_fold{i}_M": np.tile([1., 1., 0.], (4, 1))
                  for k in ("NN", "BL", "BR") for i in range(4)})
        saved = np.zeros((len(ARMS), len(METHODS), 2, 4))
        saved[:, METHODS.index("M")] = [[5, 7, 6, 8], [4, 4, 4, 4]]
        args = (x, b, np.array([-1, 0]), np.zeros(2, int), p, saved)
        self.assertEqual(inputs(*args)["b"][0].tolist(), [4, 6, 4, 6])
        saved[ARMS.index("BR"), METHODS.index("M"), 0, 0] *= -1
        with self.assertRaises(AssertionError):
            inputs(*args)

    def test_coverage_and_pairs(self):
        ok = np.array([[True]*4, [False]*4])
        empty = np.zeros_like(ok)
        table = cross(ok, ok, ok, empty, ok)
        self.assertEqual(table["conflict_sensitive"]["errors"], 4)
        self.assertEqual(sum(x["versions"] for x in table.values()), 4)
        p = {"M": np.ones((2, 4))}
        r = matched(p, {"M": ok}, np.array([[0, 1]]), ok, empty)
        self.assertEqual(r["methods"]["M"], {"same": 1., "both": 0.})

    def test_threshold_training_rows(self):
        f = np.repeat(np.arange(4), 4)
        x = np.arange(32.).reshape(16, 2, 1)
        p = {f"N_omit{i}{j}": np.array([1., 0.]) for i in range(4) for j in range(i+1, 4)}
        p.update({f"NN_fold{k}_M": np.tile([1., 0., 0.], (4, 1)) for k in range(4)})
        valid = np.arange(16) != 15
        cut = thresholds(x, f, valid, np.zeros((16, 2)), p)
        self.assertAlmostEqual(cut[0, 0], 13.)
        x[(f == 0) | ~valid] = 1e5
        np.testing.assert_array_equal(cut[0], thresholds(x, f, valid, np.zeros((16, 2)), p)[0])
        self.assertTrue(request(-.2, .2, True))
        self.assertFalse(request(.2, .2, False))
        with self.assertRaises(ValueError):
            request(.0, np.nan, True)
