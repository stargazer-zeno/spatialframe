"""Synthetic MQ46 controls. Run unittest discovery with test_mq46*.py.

Exercises pair exclusions, weighting, score interventions and full-run guards.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq46_pairs import pairs, exchange, measure, compare, gate, study
from mq46_switch import inputs
from unittest.mock import patch


def make(h, u):
    n = len(h)
    w = np.zeros((n, 4, 3))
    w[..., 1] = 1.
    return dict(h=np.array(h), w=w, s=np.zeros((n, 2)), u=np.repeat(np.array(u)[:, None], 2, 1),
                M=np.repeat((np.array(h)*u)[:, None], 4, 1))


class Switch(unittest.TestCase):
    def setUp(self):
        self.public = [dict(sha=i, question="q", options=["A", "B"]) for i in range(5)]
        self.idx = [dict(group=i, part="foot") for i in range(5)]
        self.y = np.array([1, 1, -1, -1, 1])
        self.edge = np.array([[0, 2, 0]])

    def test_pairs_exclude_same_photo_source_and_options(self):
        self.idx[0]["group"] = 2
        self.public[1]["sha"] = 3
        self.public[4]["options"].reverse()
        edges = pairs(self.public, self.idx, self.y)
        self.assertEqual(edges["change"][:, :2].tolist(), [[0, 3], [1, 2]])
        self.assertEqual(len(edges["fixed"]), 0)
        self.assertEqual(len(edges["keep"]), 2)

    def test_prompts_equal_not_pair_count(self):
        edges = np.array([[0, 1, 0], [0, 4, 0], [2, 3, 1]])
        pred = np.ones((5, 4))
        stats = measure(edges, {"H": pred}, self.y, np.array([2, 2, 3, 3, 2]))
        self.assertEqual(stats["methods"]["H"]["both"], 2)
        self.assertEqual(stats["methods"]["H"]["prompt_both"], .5)
        self.assertEqual(stats["methods"]["H"]["reversed"], 1)

    def test_reversal_is_not_success(self):
        m = measure(self.edge, {"H": np.tile(-self.y[:, None], 4)}, self.y, np.zeros(5))
        self.assertEqual(m["methods"]["H"]["switch"], 1)
        self.assertEqual(m["methods"]["H"]["both"], 0)

    def test_swap_acts_when_order_fixed(self):
        d = make([1, 1, 1], [1, 1, -1])
        r = exchange(self.edge, self.y, np.zeros(3), d)
        self.assertEqual(r["slot_change_if_order_correct"], 1)
        self.assertEqual(r["swap"]["U"]["broken"], 1)
        self.assertEqual(r["swap"]["h"]["broken"], 0)

    def test_swap_order_only(self):
        d = make([1, 1, -1], [1, 1, 1])
        r = exchange(self.edge, self.y, np.zeros(3), d)
        self.assertEqual(r["slot_change_if_order_correct"], 0)
        self.assertEqual(r["swap"]["U"]["broken"], 0)
        self.assertEqual(r["swap"]["h"]["broken"], 1)
        with self.assertRaises(ValueError):
            exchange(self.edge, self.y, np.arange(3), d)

    def test_two_changes_cancel(self):
        d = make([1, -1], [1, -1])
        r = exchange(np.array([[0, 1, 0]]), self.y, np.zeros(2), d)
        self.assertEqual(r["swap"]["h"]["both"], 0)
        self.assertEqual(r["swap"]["U"]["both"], 0)
        self.assertEqual(r["swap"]["hU"]["both"], 1)

    def test_partial_coverage_keeps_denominator(self):
        d = make([1, 1, 0, -1, 1], [1, 1, 0, 1, 1])
        d["M"][2] = -1
        pred = {k: d["M"] for k in ("M", "H", "SA", "BBh")}
        r, _ = study(self.public, self.idx, self.y, np.zeros(5, int), np.zeros(5, int), pred, d)
        self.assertEqual(r["change"]["n"], 6)
        self.assertEqual(r["change"]["missing"], 3)
        self.assertEqual(r["change"]["methods"]["M"]["both"], 6)
        self.assertFalse(gate(dict(a=r, b=r)))

    def test_clusters_tied_and_one_cluster(self):
        result = compare(np.array([.5, -.5]), np.array([3, 3]))
        self.assertEqual(result["ties"], 1)
        self.assertIsNone(result["ci"])

    @patch("mq46_switch.lower_jobs", return_value=("smoke", []))
    @patch("mq46_switch.checked", return_value=[])
    @patch("mq46_switch.validate_seal", return_value="lower")
    def test_reject_smoke_before_scores(self, *mocks):
        with self.assertRaisesRegex(ValueError, "smoke"):
            inputs(None, None, None, None, None, (Path("."), 1, 2), (1, 2), None)
