"""Synthetic tests of the MQ118 review budget, action pairing and exact controls."""
import itertools
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq118_select import rank, position
from mq118_decode import policies
from mq118_score import assignment, statistics, indicators
from mq118_opportunity import conditional
from mq118_audit import decode


class WristTests(unittest.TestCase):
    def test_rank_uses_the_reliable_side(self):
        rows = [dict(sha=s, state=state, confidence=v)
                for s, state, v in (("a", 3, None), ("b", 1, .7), ("d", -1, .5), ("c", 1, .5))]
        self.assertEqual(rank(rows, 1), {"c"})
        self.assertEqual(rank(rows[::-1], 2), {"c", "d"})
        with self.assertRaises(ValueError):
            rank(rows, 4)

    def test_actor_and_order(self):
        v = dict(name="cup", i=2, person=[1, 1, 7, 9], size=[10, 10], sha="x")
        jobs = [dict(v, points=[[2, 5], [5, 6]])]
        wrists = [[5, 6, .7], [2, 5, .1]]
        position(v, wrists, jobs, [0, 1])
        with self.assertRaises(ValueError):
            position(v, wrists, jobs, [0, 0])
        with self.assertRaises(ValueError):
            position(dict(v, person=[1, 1, 8, 9]), wrists, jobs, [0, 1])

    def test_policies(self):
        d = dict(panel=np.array(["source", "source", "transfer", "crossed", "transfer"]),
                 single=np.array([1, 1, 1, 1, 0], bool), selected=np.array([1, 0, 1, 1, 0], bool),
                 available=np.array([1, 1, 0, 0, 0], bool),
                 base=np.ones((5, 2), int), direct=-np.ones((5, 2), int),
                 st=np.array([[0, 0]]*4+[[85, 86]]), dt=np.full((5, 2), 100))
        d["weak"], d["wt"] = d["direct"].copy(), d["dt"].copy()
        d["weak"][:2] *= -1
        d["wt"][:2] += 12
        policies(d)
        np.testing.assert_array_equal(d["C"][:, 0], [-1, 1, -1, -1, 1])
        np.testing.assert_array_equal(d["F"][:, 0], [-1, -1, -1, -1, 1])
        np.testing.assert_array_equal(d["W"][:, 0], [1, 1, -1, 0, 1])
        np.testing.assert_array_equal(d["W_tokens"][:, 0], [112, 0, 100, 0, 85])
        self.assertEqual(d["C_tokens"][3, 0], 100)
        d["selected"][4] = True
        with self.assertRaises(ValueError):
            policies(d)

    def test_signed_pair(self):
        scores = np.zeros((2, 10))
        scores[1, 0] = 1
        scores[0, 8] = 2
        r = dict(tokens=[90, 90], scores=scores)
        self.assertEqual(decode(r, True), (1, 180))
        self.assertEqual(decode(r, False, -1), (-1, 180))
        scores[1, 8] = 2
        self.assertEqual(decode(r, False, -1), (0, 180))

    def test_shared_outcomes(self):
        scores = np.array([[1, 1], [1, -1], [0, -1]])
        y = np.ones(3)
        self.assertEqual(statistics(scores, y), dict(correct=[2, 1], unanswered=[1, 0],
                                                     failed_together=1, correct_together=1))
        np.testing.assert_array_equal(indicators(scores, y)[:, 2:], [[1, 1], [1, 0], [0, 0]])

    def test_random_matches_exhaustive(self):
        x = np.array([1, 0, -1, 0, 0, -1, 1])
        g = [np.arange(3), np.arange(3, 7)]
        pick = np.array([1, 0, 1, 1, 0, 0, 0], bool)
        seen = Counter(int(sum(x[list(u+v)])) for u, v in
                       itertools.product(itertools.combinations(g[0], 2), itertools.combinations(g[1], 1)))
        z = assignment(x, list(zip(g, (2, 1))), pick)
        self.assertEqual(z["counts"], {str(v): str(n) for v, n in seen.items()})
        self.assertEqual(z["mean"], conditional(g, pick, x)["mean"])
        with self.assertRaises(ValueError):
            assignment(x, list(zip(g, (1, 1))), pick)

    def test_large_counts(self):
        x = np.zeros(102, int)
        ix = [np.arange(26), np.arange(26, 91), np.arange(91, 102)]
        pick = np.zeros(len(x), bool)
        for group, k in zip(ix, (8, 19, 3)):
            pick[group[:k]] = True
        z = assignment(x, list(zip(ix, (8, 19, 3))), pick)
        self.assertEqual(z["assignments"], "3176196532524675960300000")
        self.assertEqual(z["counts"], {"0": z["assignments"]})
        self.assertEqual(z["tail_ge"], 1.)


if __name__ == "__main__":
    unittest.main()
