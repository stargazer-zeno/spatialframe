"""Synthetic geometry, fallback, supplemental input and matched-cost checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq115_track import centers, retained, filters
from mq115_decode import routes, policies
from mq115_score import distribution


class TrackTests(unittest.TestCase):
    @staticmethod
    def example():
        d = dict(ids=np.arange(7), visible=np.array([1, 1, 1, 0, 0, 2, 2]),
                 gap=np.array([1, 1, 1, 1, 1, 1, 0], bool),
                 question=np.array([1, 0, 1, 0, 1, 0, 0], bool),
                 track=np.array([1, 1, 0, 1, 0, 0, 0], bool),
                 keep=np.array([0, 1, 1, 0, 0, 0, 0], bool),
                 part=np.array(["foot"]*7), quality=np.array([.9, .6, .8, .7, .6, 0, 0]),
                 side=np.array([1, -1, -1, 0, 0, 0, 0]), order=np.array([1, -1, 1, 1, 1, 0, 0]))
        d.update({"use_"+k: v for k, v in filters(d).items()})
        return d

    def test_lone_foot(self):
        pts = [[0, 0, 0] for _ in range(133)]
        pts[20], pts[22] = [30, 50, .5], [40, 50, .8]
        self.assertEqual(centers(pts, [100, 100], "foot"), [None, (35., 50.)])

    def test_no_anchor_or_swap(self):
        pair = [(20, 50), (70, 50)]
        self.assertFalse(retained([None, None], pair, (100, 100)))
        self.assertFalse(retained([None, pair[0]], pair, (100, 100)))
        self.assertTrue(retained([None, pair[1]], pair, (100, 100)))

    def test_both_and_boundary(self):
        old = [(4, 8), (7, 8)]
        self.assertTrue(retained(old, [(2, 8), (9, 8)], (60, 80)))
        self.assertFalse(retained(old, [(2, 8), (12, 8)], (60, 80)))
        self.assertTrue(retained([(0, 0), None], [(3, 4), (9, 8)], (60, 80)))
        self.assertFalse(retained([(0, 0), None], [(4, 4), (9, 8)], (60, 80)))

    def test_priority(self):
        d = self.example()
        m = routes(d)
        for a, expected in dict(A=[1], P=[0, 2, 4], V=[4], X=[0, 1, 2, 4], T=[0, 1, 3]).items():
            self.assertEqual(np.flatnonzero(m[a][0]).tolist(), expected)
        self.assertEqual(np.flatnonzero(m["A"][1]).tolist(), [0, 2])
        self.assertFalse(m["A_D"][1].any())
        self.assertFalse(any((a & b).any() for a, b in m.values()))

    def test_prior_confidence(self):
        d = self.example()
        self.assertEqual(np.flatnonzero(d["use_GA"]).tolist(), [0])
        self.assertEqual(np.flatnonzero(d["use_GT"]).tolist(), [0, 2, 3])
        self.assertEqual(np.flatnonzero(d["use_GX"]).tolist(), [0, 1, 2, 3])

    def test_new_votes_and_budget(self):
        d = self.example()
        d.update(q4Q=np.array([-1, 1, -1, 1, 1, 1, 1]), q4S=np.array([1, -1, -1, 1, 1, 1, 1]),
                 q4P=np.array([-1, -1, -1, 1, 1, 1, 1]), q4V=np.array([1, -1, -1, 1, 1, 1, 1]),
                 q4K=np.ones(7, int), q4more=np.zeros(7, bool))
        z = np.zeros((2, 2, 10))
        z[:, 0, 8] = z[:, 1, 6] = 1
        p, votes, cost = policies(d, "q4", z)
        self.assertEqual(votes.tolist(), [-1, -1, -1, 1, 1, 0, 0])
        self.assertEqual(cost["A"], cost["GA"])
        self.assertEqual(cost["A"]["inputs"], 9)
        self.assertEqual(p["T"][-1], 1)
        with self.assertRaises(ValueError):
            policies(d, "q4", z[:1])

    def test_exact_randomization(self):
        d = self.example()
        d.update(q4_S=np.ones(7, int), q4_A=np.ones(7, int), q4votes=np.array([-1, 1, -1, 1, 1, 0, 0]))
        r = distribution(d, "q4", "A", np.ones(7, int))
        self.assertEqual(r["eligible_strata"], ["foot1"])
        self.assertEqual(r["counts"], {"5": 2, "6": 1})
        self.assertAlmostEqual(r["p_at_least"], 1/3)


if __name__ == "__main__":
    unittest.main()
