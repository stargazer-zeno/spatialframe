"""MQ132 regression checks with synthetic prompts and predictions.

Run python -B -m unittest discover -s tests -p 'test_mq132*.py' -v.
No training, image or model archives are required.
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq132_select import keys, possible
from mq132_lock import replace
from mq132_score import main, pairs
from mq132_stats import distribution, matched_null, estimate, equal_by_prompt, events
from mq132_audit import inverted, reconstruct, concentration


class PairTests(unittest.TestCase):
    def test_full_prompt(self):
        row = dict(question="same", options=["A left", "B right"])
        out = keys([row, dict(row), dict(row, options=["A  left", "B right"]),
                    dict(row, question="same ")])
        self.assertEqual(out.tolist(), [0, 0, 1, 2])

    def test_cap_uses_source_multiplicity(self):
        result = possible(np.zeros(5), np.array([1, 1, 1, 1, 2]), np.ones(5, bool))
        self.assertEqual(result["disjoint_upper"], 1)
        self.assertEqual(result["cross_source_pairs"], 4)

    def test_no_repair_after_zip(self):
        d = dict(prompt=np.zeros(4), source=np.array([1, 2, 1, 3]))
        y = np.array([-1, -1, 1, 1])
        ix, alt = pairs(d, y, np.ones(4, bool))
        self.assertEqual(ix.tolist(), [[1, 3]])
        self.assertEqual(alt[0].tolist(), [[0, 3], [1, 2], [1, 3]])
        self.assertEqual(reconstruct(d["prompt"], d["source"], y, np.ones(4, bool))[0][1], [(1, 3)])

    def test_rematch_indexes_original_rows(self):
        d = dict(prompt=np.zeros(4), source=np.arange(4))
        ix, alt = pairs(d, np.array([-1, 1, -1, 1]), np.array([False, True, True, False]))
        self.assertEqual(ix.tolist(), [[2, 1]])
        self.assertEqual(alt[0].tolist(), [[2, 1]])

    def test_one_way_replacement(self):
        start = np.array([[1, -1], [1, -1]])
        out = replace(start, -start, np.array([False, True]))
        self.assertEqual(out.tolist(), [[1, -1], [-1, 1]])
        self.assertEqual(start[1, 0], 1)

    def test_distribution_vs_complete_enumeration(self):
        for n in range(2, 9):
            for k in range(1, n//2+1):
                for r in range(n+1):
                    exact = Counter(sum(i not in take and i+1 in take for i in range(0, 2*k, 2))
                                    for take in combinations(range(n), r))
                    self.assertEqual(distribution(n, r, k), exact)
                    self.assertEqual([exact[j] for j in range(k+1)], inverted(n, r, k))

    def test_unused_rows_affect_null(self):
        fixed = np.array([[0, 1]])
        r = matched_null(np.array([-1, 1, 1]), np.zeros(3), fixed, [fixed])
        self.assertAlmostEqual(r["tail_ge"], 1/3)

    def test_abstention_not_repeat(self):
        fixed = np.array([[0, 1], [2, 3]])
        v = np.array([0, 0, 1, -1])
        r = events(v, fixed)
        self.assertEqual(r["repeated"].sum(), 0)
        self.assertEqual(r["reversed"].sum(), 1)
        self.assertEqual(r["unanswered"].sum(), 1)
        self.assertEqual(matched_null(v, np.zeros(4), fixed, [fixed])["mean"], .5)

    def test_disjointness_required(self):
        ix = np.array([[0, 1], [0, 2]])
        with self.assertRaises(ValueError):
            matched_null(np.array([-1, 1, 1]), np.zeros(3), ix, [ix])

    def test_group_intervals(self):
        v = np.array([[1], [1], [0]])
        result = estimate(v, np.array([0, 0, 1]))
        self.assertEqual(result["leave_one"], [[0., 100.]])
        self.assertIsNone(estimate(v, np.zeros(3))["ci95"])
        self.assertEqual(equal_by_prompt(v, np.array([0, 0, 1])).mean(), .5)

    def test_unequal_multiplicity(self):
        blocks = [([], [], [(0, 1), (0, 2)]), ([], [], [(3, 4)])]
        pred = {a: np.zeros((5, 1), int) for a in ("L", "E", "DW", "RE", "W", "H")}
        pred["M"] = np.array([[-1], [1], [1], [1], [1]])
        result = concentration(blocks, pred, 2)
        self.assertEqual(result["changes"]["M-H"]["equal_prompt_pp"], [50.])
        self.assertEqual(result["changes"]["M-H"]["largest_net"], [2])

    def test_require_lock(self):
        with patch("mq132_score.frozen", side_effect=ValueError), patch("mq132_score.answers") as read:
            with self.assertRaises(ValueError):
                main(*([None]*6))
            read.assert_not_called()
