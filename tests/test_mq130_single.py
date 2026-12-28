"""Unit checks for MQ130 transfer, order alignment, request isolation and scoring.

Run python -B -m unittest discover -s tests -p 'test_mq130*.py' -v.
Uses only artificial observations.
"""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq130_select import boundary, select
from mq130_replay import execute, decide
from mq130_score import breakdown, exact, main


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.p = np.repeat(["hand", "foot", "leg"], 3)
        self.g = np.arange(9)
        self.q = np.array([.6, .71, 1.1, .6, .6, .82, .62, .71, .83])
        self.use = np.ones(9, bool)

    def test_boundary_and_ties(self):
        self.assertEqual(boundary(np.arange(8)[::-1]), (2, 1))
        masks, info = select(self.p, self.g, self.q, self.use)
        self.assertEqual(np.where(masks["R"])[0].tolist(), [0, 3])
        self.assertEqual(np.where(masks["X"])[0].tolist(), [0, 3, 4])
        self.assertEqual(info["foot"]["target_at_cut"], 2)
        self.assertEqual(info["foot"]["source"], 6)

    def test_target_does_not_calibrate_itself(self):
        _, before = select(self.p, self.g, self.q, self.use)
        self.q[:3] = .51
        _, after = select(self.p, self.g, self.q, self.use)
        self.assertEqual(before["hand"]["threshold"], after["hand"]["threshold"])
        self.assertNotEqual(before["leg"]["threshold"], after["leg"]["threshold"])

    def test_overlap_rejected(self):
        self.g[3] = self.g[0]
        with self.assertRaises(ValueError):
            select(self.p, self.g, self.q, self.use)

    def test_invalid_source(self):
        for values in ([], [.6, .8, np.nan]):
            with self.assertRaises(ValueError):
                boundary(np.array(values))

    def test_excluded_row(self):
        self.use[0] = False
        self.q[0] = np.nan
        v, _ = select(self.p, self.g, self.q, self.use)
        self.assertFalse(any(m[0] for m in v.values()))

    def test_right_positive_and_tolerance(self):
        mean, agree, ok = decide(-1, [[1e-12, 1], [3, -3], [1, 4]])
        self.assertEqual(mean.tolist(), [1, 0, 1])
        self.assertEqual(agree.tolist(), [-1, -1, 1])
        self.assertEqual(ok.tolist(), [False, False, True])

    def test_opposite_sides_and_near_zero(self):
        mean, agree, ok = decide(1, [[-5, -3], [-3, 1], [-1e-12, -1e-12]])
        self.assertEqual(mean.tolist(), [-1, -1, 0])
        self.assertEqual(agree.tolist(), [-1, 1, 1])
        self.assertEqual(ok.tolist(), [True, False, False])

    def test_missing_or_extra_response(self):
        use = np.array([True, False])
        d = dict(ids=np.array([1, 3]), C=use, X=use)
        m = dict(votes=np.ones((2, 3), int), bill=np.zeros((2, 5), int))
        r = dict(i=1, pair=[[-1, 1]]*3, bill=[10, 10, 20, 2, 1])
        for req in ([], [r, r], [r, dict(r, i=3)], [dict(r, extra=2)]):
            with self.assertRaises(ValueError):
                execute(d, m, "X", req)
        run = execute(d, m, "X", [r])
        np.testing.assert_array_equal(run["agree"], m["votes"])
        np.testing.assert_array_equal(run["bill"][0], r["bill"])
        np.testing.assert_array_equal(run["bill"][1], 0)
        np.testing.assert_array_equal(m["bill"], 0)

    def test_ties_cost_and_tradeoff(self):
        orig = np.ones((2, 3), int)
        votes = dict(accepted=np.zeros((2, 3), bool), mean=np.array([[-1, 0, 1]]*2), agree=orig)
        r = breakdown(orig, votes, np.array([1, -1]), np.ones(2, bool))
        self.assertEqual(r["avoided_harm"], [1, 1, 0])
        self.assertEqual(r["lost_gain"], [1, 0, 0])
        self.assertEqual(r["blocked"], [2, 2, 0])

    def test_match_per_class(self):
        strata = [np.arange(3), np.arange(3, 5)]
        r = exact(np.array([1, -1, 0, 1, 1]), strata, np.array([True, False, False, False, True]))
        self.assertEqual(r["actual"], 2)
        self.assertEqual(r["assignments"], "6")
        self.assertEqual(r["tail_ge"], .33333333)

    def test_score_requires_lock(self):
        with patch("mq130_score.frozen", side_effect=ValueError), patch("mq130_score.answers") as answers:
            with self.assertRaises(ValueError):
                main(*([None]*5))
            answers.assert_not_called()
