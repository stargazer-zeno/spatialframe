"""Exercise MQ123 on synthetic poses, archive requests and exhaustive small controls."""
from collections import Counter
from itertools import combinations, product
from math import comb
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq123_inputs import evidence, alter
from mq123_frozen import request_masks
from mq123_random import joint, pair_counts
from mq123_audit import grouped, state
from mq123_score import panel
from mq122_replay import run


class PartialTests(unittest.TestCase):
    def setUp(self):
        self.pts = np.zeros((133, 3))
        self.size = (100, 80)
        self.good = [0, 0, .5]
        self.r = dict(i=7, kind="single", vote=1, h=0, xy=[], order=1)

    def check(self, part, vote, tag):
        self.assertEqual(evidence(self.pts, self.size, part), (vote, tag))
        if vote:
            self.assertEqual(state(self.pts, self.size, part, vote), tag != "none")

    def test_hand_dense_or_wrist(self):
        self.pts[9] = self.good
        self.check("hand", -1, "none")
        self.pts[112] = self.good
        self.check("hand", -1, "hand_points")
        self.pts[113:116] = self.good
        self.check("hand", -1, "hand_points")
        self.pts[132] = self.good
        self.check("hand", 0, "excluded")
        self.pts[9] = 0
        self.pts[91] = self.good
        self.check("hand", 1, "hand_points")

    def test_foot_toes_have_no_heel(self):
        self.pts[[17, 19, 20, 21]] = self.good
        self.check("foot", -1, "toe")
        self.pts[22] = self.good
        self.check("foot", 0, "excluded")
        self.pts[17] = 0
        self.check("foot", 1, "heel")

    def test_leg_bounds_and_partial(self):
        self.pts[[14, 16]] = self.good
        for bad in ([0, 10, .499], [100, 10, 1], [9, 80, 1], [-1, 10, 1]):
            self.pts[13] = bad
            self.check("leg", 1, "none")
        self.pts[13] = [99, 79, .5]
        self.check("leg", 1, "knee")
        self.pts[13] = 0
        self.pts[15] = self.good
        self.check("leg", 1, "ankle")

    def test_incomplete_both_no_direction(self):
        self.pts[[13, 16]] = self.good
        self.check("leg", 0, "excluded")
        self.pts[91] = [np.nan, 0, 1]
        with self.assertRaises(ValueError):
            evidence(self.pts, self.size, "hand")

    def test_unchanged_other_routes(self):
        for kind in ("geometry", "direct", "restored", "depth", "original"):
            row = dict(self.r, kind=kind)
            for arm in ("P", "D85"):
                self.assertEqual(alter(row, "excluded", arm), row)
        with self.assertRaises(ValueError):
            alter(self.r, "excluded", "P")
        with self.assertRaises(ValueError):
            alter(dict(self.r, h=1), "ankle", "P")

    def test_no_unpaid_response(self):
        r = alter(self.r, "none", "P")
        p = dict(i=7, kind="direct", margins=[[3, -3], [2, 1], [-2, 1]], tiles=1, tokens=[280, 290])
        with self.assertRaises(ValueError):
            run([r], [p])
        self.assertEqual(run([r], [])[7][0], [1, 1, 1])
        for row in (alter(r, "heel", "P"), alter(r, "none", "D85")):
            with self.assertRaises(ValueError):
                run([row], [])
            self.assertEqual(run([row], [p])[7], ([0, 1, -1], (570, 2, 1)))

    def test_masks(self):
        v = request_masks(np.array(["excluded", "none", "hand_points", "heel", "ankle"]))
        self.assertFalse(v["S"].any())
        self.assertEqual(v["P"].tolist(), [False, False, True, True, True])
        self.assertEqual(v["D85"].tolist(), [False, True, True, True, True])

    def test_joint_mass_by_exhaustion(self):
        x, y = [0, -2, -2, 2, 3], [0, 0, 0, 1, 1]
        for k in range(6):
            brute = Counter((sum(x[j] for j in a), sum(y[j] for j in a))
                            for a in combinations(range(5), k))
            self.assertEqual(pair_counts(x, y, k), brute)
            self.assertEqual(grouped(list(zip(x, y)), k), brute)
        with self.assertRaises(ValueError):
            pair_counts(x, y, 6)

    def test_large_counts_unchanged_rows(self):
        dist = pair_counts([0]*72, [0]*72, 36)
        self.assertEqual(dist, {(0, 0): comb(72, 36)})

    def test_cost_matched_multi_part_draw(self):
        d = np.array([[1, 0, 1], [-1, -1, -1], [0, 0, 0], [0, -1, 0], [1, 1, 1]])
        groups = [(np.arange(2), 1), (np.arange(2, 5), 2)]
        choose = np.array([True, False, True, True, False])
        result = joint(d, groups, choose)
        brute = []
        for a, b in product(combinations(range(2), 1), combinations(range(2, 5), 2)):
            selected = d[list(a+b)]
            brute.append([selected.sum(), selected.max(1).sum()])
        self.assertEqual(result["assignments"], "6")
        self.assertEqual(result["actual"], [1, 1])
        np.testing.assert_allclose(result["mean"], np.mean(brute, axis=0), atol=1e-6)
        self.assertEqual(result["tail_both"], round(sum(s >= 1 and t >= 1 for s, t in brute)/6, 9))
        with self.assertRaises(ValueError):
            joint(d, groups, ~choose)

    def test_simultaneous_failure_and_tie(self):
        a = np.array([[1]*3, [-1]*3])
        b = np.array([[0, -1, -1], [1, -1, -1]])
        d = dict(S=a, P=b, D85=b, state=np.array(["heel", "knee"]),
                 group=np.array([1, 1]), extra=np.ones((2, 3), int))
        r = panel(d, np.ones(2, bool), np.ones(2, int), False)
        self.assertEqual(r["scores"]["P"]["explicit_wrong"], 0)
        self.assertEqual(r["scores"]["P"]["failed"], 1)
        changes = r["changes"]["P-S"]
        self.assertEqual(changes["models"][0]["tie_harm"], 1)
        self.assertEqual(changes["shared"]["rescued"], 1)
        self.assertEqual(changes["shared"]["new"], 1)
