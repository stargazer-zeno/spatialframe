"""Synthetic tests for MQ38. Run unittest discover -s tests -p 'test_mq38*.py'."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq38_source import positions, condition
from mq38_rules import geometry, fit_cut, accept, split, crossfit
from mq38_balance import cut, auc, fold
from mq38_stats import group
from mq38_run import scope


def observation(label, distance, photo, noun):
    return dict(keep=label, edge=distance, center=distance+.1, shift=.4,
                slot=0, name=noun, person=photo, photo=photo)


class Visibility(unittest.TestCase):
    def test_candidates(self):
        k = [0]*408
        k[27:30] = [10, 10, 2]
        k[30:33] = [20, 30, 1]
        for j in range(4):
            k[(115+j)*3:(116+j)*3] = [40, 10, 2]
        w, c = positions(k, (100, 100))
        self.assertEqual(w, [[10, 10], None])
        self.assertEqual(condition(c, (100, 100)), "left")
        k[119*3:120*3] = [40, 10, 2]
        w2, c2 = positions(k, (100, 100))
        self.assertEqual(w2, w)
        self.assertEqual(c2[1], [40, 10])
        self.assertEqual(condition(c2, (100, 100)), "both")

    def test_boundaries(self):
        k = [0]*408
        k[30:33] = [100, 50, 2]
        self.assertEqual(positions(k, (100, 100))[0], [None, None])
        self.assertEqual(condition([[12, 1], [12, 99]], (100, 100)), "close")
        self.assertEqual(condition([[12, 1], [20, 1]], (100, 100)), "both")

    def test_masking(self):
        r = dict(hands=[[3, 1], [5, 1]], state="both", side=0, flags=[2, 2],
                 box=[1, 1, 20, 20], obj=[3, 4, 7, 8], size=[100, 100],
                 name="a", person=0, photo="x", people=1)
        d, m = split([r])
        self.assertFalse(d)
        self.assertEqual([v["keep"] for v in m], [1, 0])
        r["hands"][1] = [40, 20]
        self.assertEqual(split([r])[1][0], m[0])

    def test_geometry(self):
        a = geometry([4, 3], [0, 0, 6, 8], [3, 2, 5, 4])
        b = geometry([8, 6], [0, 0, 12, 16], [6, 4, 10, 8])
        self.assertEqual(a, b)
        self.assertEqual(a["edge"], 0)
        with self.assertRaises(ValueError):
            geometry([0, 0], [1, 1, 1, 2], [1, 2, 3, 4])


class Threshold(unittest.TestCase):
    def test_ties_and_empty(self):
        self.assertEqual(fit_cut(np.array([3, 3]), np.array([0, 1])), "always")
        self.assertEqual(fit_cut(np.array([]), np.array([])), "always")
        self.assertEqual(fit_cut(np.array([0, 0]), np.array([0, 0])), "never")
        self.assertEqual(fit_cut(np.array([1, 2, 2]), np.array([1, 0, 0])), 1.5)

    def test_random_weighted_brute_force(self):
        rng = np.random.default_rng(12)
        for n in range(4, 24):
            x = rng.integers(0, 5, n)
            y = rng.integers(0, 2, n)
            y[:2] = [1, 0]
            data = [dict(keep=int(b), edge=float(v)) for v, b in zip(x, y)]
            for p, count in ((int(y.sum()), n), (1, 2), (5, 6)):
                w = np.where(y, p*(n-y.sum()), (count-p)*y.sum())
                optimum = max((w[(x <= t) == y].sum(), int((x <= t).sum())) for t in range(-1, 5))
                th = cut(data, p, count)
                z = np.array([accept(i, th) for i in x])
                self.assertEqual((w[z == y].sum(), z.sum()), optimum)
                if count == n and p == int(y.sum()):
                    self.assertEqual(th, fit_cut(x, y))

    def test_auc(self):
        rows = [dict(keep=1, edge=1), dict(keep=0, edge=2), dict(keep=0, edge=1)]
        self.assertEqual(auc(rows), .75)
        self.assertIsNone(auc(rows[:1]))

    def test_photo_and_name_exclusion(self):
        train = [observation(1, .1, "x", "a"), observation(1, .4, "x", "b"),
                 observation(1, .2, "y", "c"), observation(0, .7, "z", "c")]
        hidden = [observation(y, .9-y*.8, p, "b") for p in ("x", "z") for y in (0, 1)]
        before, pred = crossfit(train, hidden)
        a = fold(train, hidden, "a")
        self.assertEqual(before["a"]["single"]["n"], 2)
        self.assertEqual(before["a"]["masked"]["n"], 2)
        for r in train[:2]+hidden[:2]:
            r["keep"] = 1-r["keep"]
        after, changed = crossfit(train, hidden)
        self.assertEqual(before["a"], after["a"])
        self.assertEqual(a, fold(train, hidden, "a"))
        self.assertEqual(pred[0], changed[0])

    def test_scoring(self):
        d = [observation(0, 1, "p", "a"), observation(1, 0, "p", "a"),
             observation(1, 0, "q", "b")]
        _, pred = crossfit(d, [])
        r = group(d, pred, lambda _: True)
        self.assertEqual((r["n"], r["photos"], r["hits"]["keep"]), (3, 2, 2))
        self.assertEqual(r["macro"]["keep"], .75)

    def test_names_whole_words(self):
        known, s = scope({"a": "Holds bat", "b": "holding a battery"}, {"a": -1, "b": 3}, {"bat"})
        self.assertEqual(known, {"bat"})
        self.assertEqual(s["holds"]["matched"], 1)
        self.assertEqual(s["unilateral_holds"]["matched"], 1)
