"""Synthetic two-scale policies and independent checks of exact randomization."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))

from mq114_scale import evidence, follow, policies
from mq114_score import draw, exact
from mq114_audit import counts


def pose(reverse=False):
    p = [[0, 0, 0] for _ in range(133)]
    for i, x, y in [(0, 50, 10), (5, 30, 25), (6, 70, 25),
                    (13, 35, 55), (14, 65, 60), (15, 35, 75), (16, 65, 85)]:
        p[i] = [x, y, 1]
    if reverse:
        for i in (13, 15):
            p[i], p[i+1] = p[i+1], p[i]
    return p


class ScaleTests(unittest.TestCase):
    def test_screen_geometry_independent_of_order(self):
        def read(r):
            return evidence(pose(r), [100, 100], "leg", "up")
        h, xy, _, z, vote = read(False)
        h2, xy2, _, z2, v2 = read(True)
        self.assertEqual((h, h2, vote, v2), (1, -1, -1, -1))
        self.assertEqual(xy, xy2)
        self.assertEqual(z, z2)
        self.assertAlmostEqual(z, -.1/.035)

    def test_track_and_order(self):
        p = pose()
        h, xy, *_ = evidence(p, [100, 100], "leg", "up")
        for views, expected in [([p], "no_match"), ([p, p], "matched"),
                                ([p, p, p], "multiple"), ([p, pose(True)], "reordered")]:
            state, _, z = follow(views, len(views)-1, [100, 100], "leg", "up", xy, h)
            self.assertEqual(state, expected)
            self.assertEqual(np.isfinite(z), expected == "matched")

    def test_moved_and_overflow(self):
        p, q = pose(), pose()
        q[15][0] += 20
        h, xy, *_ = evidence(p, [100, 100], "leg", "up")
        self.assertEqual(follow([p, q], 1, [100, 100], "leg", "up", xy, h)[0], "moved")
        self.assertEqual(follow([p]*9, 9, [100, 100], "leg", "up", xy, h)[0], "overflow")

    @staticmethod
    def example():
        return dict(rule=np.array([1, 1, 1, -1, 0]), ids=np.array([4, 2, 1, 7, 8]),
                    part=np.array(["foot"]*3+["leg"]*2), code=np.array(["up"]*5),
                    full=np.array([1., 1., 1., -2., .5]),
                    crop=np.array([1., -1., np.nan, -.99, 3.]))

    def test_reverse_missing_and_weak(self):
        p = policies(self.example())
        for k, v in dict(C=[1, 0, 1, 1, 0], S=[1, 1, 0, 0, 0], A=[1, 0, 0, 0, 0]).items():
            np.testing.assert_array_equal(p[k], v)
        np.testing.assert_array_equal(p["A"].astype(int)-p["S"], p["C"].astype(int)-p["M"])

    def test_within_stratum_ties(self):
        p = policies(self.example())
        np.testing.assert_array_equal(p["GA"], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(p["GC"], [0, 1, 1, 1, 0])

    def test_complete_mass(self):
        values = np.array([1, -1, 1, 0, -1, 0, 0])
        for n in range(len(values)+1):
            ref = Counter(map(sum, combinations(values, n)))
            self.assertEqual(draw(values, n), ref)
            self.assertEqual(counts([list(range(7))], values, np.arange(7) < n), ref)
        with self.assertRaises(ValueError):
            draw(values, -1)

    def test_random_comparator(self):
        d = self.example()
        d.update({"use_"+k: v for k, v in policies(d).items()})
        d["q4R"] = np.ones(5, int)
        d["q4M"] = np.array([-1, -1, 1, -1, 1])
        d["q4A"] = np.array([-1, 1, 1, 1, 1])
        res = exact(d, "q4", np.array([-1, 1, 1, 1, 1]), "A")
        self.assertEqual(res["counts"], {"3": "1", "4": "1", "5": "1"})
        self.assertEqual(res["mean"], 4.)
        self.assertAlmostEqual(res["p_at_least"], 1/3)


if __name__ == "__main__":
    unittest.main()
