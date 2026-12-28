"""Exercise MQ121 routing, direct fallback, exact null, costs and audit with synthetic cases."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq121_inputs import route, coverage
from mq121_decode import combine, ledger
from mq121_score import contrast, single_control, summary
from mq121_audit import action, visible


class BodyTests(unittest.TestCase):
    def setUp(self):
        self.side = np.array([0, 1, -1, 0, 0])
        self.q = np.array([False, False, True, True, False])
        self.paired = np.array([True, False, False, False, False])
        self.m = route(self.side, self.q, self.paired)

    def test_overlap_is_the_only_priority_difference(self):
        self.assertEqual(self.m["V"].tolist(), [1, 2, 2, 3, 0])
        self.assertEqual(self.m["P"].tolist(), [1, 2, 3, 3, 0])
        for k, values in self.m.items():
            scalar = [action(k, b, s, q) for b, s, q in zip(self.paired, self.side, self.q)]
            self.assertEqual(scalar, [("direct", "original", "single", "recovered")[i] for i in values])

    def test_reject_overlapping_primary(self):
        with self.assertRaises(ValueError):
            route(self.side, self.q, self.paired | self.q)
        with self.assertRaises(ValueError):
            route(self.side*2, self.q, self.paired)

    def test_ambiguous_pair_does_not_retry(self):
        old = np.ones((5, 3), int)
        new = -old
        new[2, 1] = 0
        direct = np.zeros_like(old)
        v = combine(self.m["V"], direct, old, self.side, new)
        p = combine(self.m["P"], direct, old, self.side, new)
        self.assertEqual(v[2].tolist(), [-1, -1, -1])
        self.assertEqual(p[2].tolist(), [-1, 0, -1])
        self.assertEqual(p[4].tolist(), [0]*3)

    def test_payment_is_not_based_on_answer(self):
        cost = ledger(self.m["V"], np.array([4, 0, 0, 3, 2]), np.array([2, 1, 4, 3, 1]))
        self.assertEqual((cost["inputs"], cost["iv_tiles"], cost["iv_encoded"], cost["iv_tokens"]),
                         (6, 12, 11, 9))
        with self.assertRaises(ValueError):
            ledger(self.m["V"], np.ones(5), np.ones(5))

    def test_exclusive_coverage(self):
        d = dict(side=self.side, recover=self.q, V=self.m["V"], h=self.paired, group=np.arange(5))
        freq = coverage(d, np.ones(5, bool))
        for k in ("original", "neither", "single_only", "pair_only", "overlap"):
            self.assertEqual(freq[k], 1)

    def test_random_preserves_part_and_right_total(self):
        s = np.array([-1, 1, 1, 1])
        result = single_control(s, s, np.array(["a", "a", "b", "b"]))
        self.assertEqual(result["counts"], {"2": "1", "4": "1"})
        self.assertEqual((result["mean"], result["tail_ge"]), (3, .5))

    def test_same_group_resampling_and_unanswered(self):
        old = np.array([0, -1, 1])
        new = np.array([1, 1, 0])
        delta = contrast(new, old, np.ones(3), np.array([1, 1, 1]), True)
        self.assertEqual((delta["gain"], delta["harm"], delta["tie_rescued"], delta["tie_harm"]),
                         (2, 1, 1, 1))
        self.assertEqual(delta["ci95_pp"], [33.333, 33.333])

    def test_joint_unanswered_is_not_explicitly_wrong(self):
        summary_row = summary(np.array([[-1, -1, 0], [-1, -1, -1], [1, 1, 1]]), np.ones(3))
        self.assertEqual((summary_row["failed"], summary_row["explicit_wrong"], summary_row["all_correct"]),
                         (2, 1, 1))

    def test_hand_landmarks_can_replace_wrist(self):
        pts = [[1, 1, .1] for _ in range(133)]
        for i in range(91, 96):
            pts[i][2] = .5
        current = dict(joints=[pts], boxes=[[0, 0, 50, 50]])
        self.assertEqual(visible(current, 50, 50, "hand"), -1)
        pts[10][2] = .5
        self.assertEqual(visible(current, 50, 50, "hand"), 0)
