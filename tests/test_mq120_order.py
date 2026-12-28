"""Exercise the MQ120 sign convention, fixed quotas, controls and audit on synthetic data."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq120_decode import decide
from mq120_score import possible
from mq120_audit import compare, aggregate


class OrderChecks(unittest.TestCase):
    def masks(self, margins, s=None, use=None, panel=None, sha=None):
        n = len(margins)
        return decide(np.array(s or [-1]*n), np.array(margins, dtype=float),
                      np.array(use or [True]*n), np.array(panel or ["source"]*n),
                      np.array(sha or list(map(str, range(n)))))

    def test_same_letter_is_different_body_side(self):
        self.assertEqual(compare([[1, 4], [2, 3]], -1), ("BB", 1, False, 1))
        self.assertEqual(compare([[4, 1], [3, 2]], 1), ("AA", -1, False, 1))
        self.assertEqual(compare([[1, 4], [3, 2]], -1), ("BA", 1, True, 2))
        self.assertEqual(compare([[4, 1], [2, 3]], 1), ("AB", -1, True, 2))

    def test_propose_reject_and_preserve(self):
        p, a, m = self.masks([[2, -1], [3, 1], [-2, -1], [2, 2], [1, -1]],
                             [-1, -1, 1, -1, -1], [True, True, True, False, True])
        self.assertEqual(p.tolist(), [True, True, True, False, False])
        self.assertEqual(a.tolist(), [False, True, True, False, False])
        np.testing.assert_array_equal(m, a)

    def test_ties_never_pass(self):
        p, a, _ = self.masks([[0, 2], [1e-12, 1], [2e-12, 1]])
        self.assertTrue(p.all())
        self.assertEqual(a.tolist(), [False, False, True])

    def test_strength_uses_absolute_mean_and_local_quota(self):
        p, a, m = self.masks([[100, -99], [2, 1], [8, -1], [40, -1]],
                             panel=["source"]*3+["transfer"])
        self.assertTrue(p.all())
        self.assertEqual(a.tolist(), [False, True, False, False])
        self.assertEqual(m.tolist(), [False, False, True, False])

    def test_deterministic_ranking_and_inactive_rows(self):
        p, a, m = self.masks([[3, -1], [1, 1], [4, 4]], use=[True, True, False], sha=["a", "b", "c"])
        self.assertEqual(m.tolist(), [True, False, False])
        self.assertEqual(a.tolist(), [False, True, False])
        self.assertEqual(int(p.sum()), 2)

    def test_exact_random_upper_bound(self):
        v = possible(np.array([1, 1, -1, -1]), [(np.arange(3), 2), (np.array([3]), 1)],
                     np.array([True, True, False, True]))
        self.assertEqual(v["counts"], {"-1": "2", "1": "1"})
        self.assertEqual((v["upper"], v["movable_groups"]), (1, 1))
        self.assertTrue(v["variable_result"])

    def test_no_effective_comparator(self):
        v = possible(np.array([1, 1]), [(np.arange(2), 1)], np.array([True, False]))
        self.assertFalse(v["variable_result"])
        self.assertEqual(v["movable_groups"], 1)
        t = possible(np.array([1, -1]), [(np.arange(2), 0)], np.array([False, False]))
        self.assertEqual((t["assignments"], t["upper"], t["movable_groups"]), ("1", 0, 0))

    def test_stopped_gains_are_not_harms_avoided(self):
        rec = dict(paired={"R-S": {"q4": dict(gain=2, harm=5)}},
                   outcomes=dict(S=dict(correct=[10]), R=dict(correct=[7])))
        v = aggregate([(rec, False), (rec, True)], 0)
        self.assertEqual(v["scores"], dict(S=20, R=14, U=17, M=17))
        self.assertEqual(v["stopped"], [5, 2])
