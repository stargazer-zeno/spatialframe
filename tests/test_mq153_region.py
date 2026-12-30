"""Synthetic checks for MQ153. Run unittest discover on candidate geometry and grouped effects."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import mq153_region as r


class RegionAudit(unittest.TestCase):
    def test_strict_requires_distinct_slots_and_valid_assignments(self):
        a, b = [0, 0, 2, 2], [3, 0, 5, 2]
        self.assertEqual(r.mapping([a, b], [a, b], 1), ([1], True))
        self.assertEqual(r.mapping([b, a], [a, b], 1), ([-1], True))
        self.assertEqual(r.mapping([b, b], [a, b], 1), ([-1, 1], False))
        self.assertEqual(r.mapping([], [a, b], -1), ([], False))
        with self.assertRaises(ValueError):
            r.mapping([a, b], [a, b], 0)

    def test_threshold_is_inclusive_and_ties_are_rejected(self):
        a, b, c = [0, 0, 2, 1], [2, 0, 4, 1], [0, 0, 4, 1]
        self.assertEqual(r.mapping([a, c], [a, b], 1), ([], False))
        self.assertEqual(r.mapping([a, [2, 0, 3, 1]], [a, b], 1), ([1], True))
        self.assertEqual(r.mapping([a, [2, 0, 2.9, 1]], [a, b], 1), ([], False))

    def test_coverage_requires_both_frames(self):
        groups = np.array([1, 1, 2, 2])
        pairs = np.array([[0, 1], [2, 3]])
        h = np.ones((4, 3), bool)
        h[1, 2] = False
        s = r.summary({"A": h}, np.array([1, 1, 1, 0], bool), groups, pairs)
        self.assertEqual((s["n"], s["pairs"], s["counts"]["A"]["paired"]), (3, 1, 0))
        with self.assertRaises(ValueError):
            r.summary({"A": h}, np.ones(4, bool), groups, pairs[[0, 0]])

    def test_difference_preserves_sign_flip_and_pair_unit(self):
        yes = np.ones((4, 3), bool)
        no = np.zeros((4, 3), bool)
        acc = dict(local=dict(J=no, A=yes), combined=dict(J=yes, A=no))
        result = r.difference(acc, np.array([[0, 1], [2, 3]]), np.array([1, 1, 2, 2]), "J")
        d = result["local_minus_combined"]
        self.assertEqual((d["single"]["net"], d["paired"]["net"]), (-8, -4))
        self.assertEqual(d["single"]["ci"], [-200., -200.])

    def test_cluster_draws_are_weighted_by_question_count(self):
        result = r.rate([1, 1, 1, -1], [1, 1, 1, 2])
        self.assertEqual(result, dict(net=2, pp=50., ci=[-100., 100.], up=1, down=1))
        with self.assertRaises(ValueError):
            r.rate([1, -1], [1])
