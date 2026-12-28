"""Synthetic tests for the fixed-routing MQ133 ablation and separate cross-check.

Run python -B -m unittest discover -s tests -p 'test_mq133*.py' -v.
No training data, models, or run folders are needed.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq132_stats import estimate
from mq133_lock import freeze, cost_vector
from mq133_stats import additions, bounds, by_prompt, describe, nonlinear
from mq133_score import main, pair_panels
from mq133_audit import independently, expansion


def endpoints(routes, before, after):
    left = np.repeat(np.array(before)[:, None], 2, 1)
    full = np.repeat(np.array(after)[:, None], 2, 1)
    return freeze(np.array(routes), left, full)


class TestAblation(unittest.TestCase):
    def test_each_switch_is_exclusive(self):
        masks, v = endpoints(["geometry", "depth", "single", "restored", "original", "direct"],
                             [-1]*6, [1]*4+[-1]*2)
        self.assertEqual(list(masks), [1, 2, 4, 8, 0, 0])
        self.assertEqual(v[:, 4, 1].tolist(), [-1, -1, 1, -1, -1, -1])
        self.assertEqual(v[:, 11, 0].tolist(), [1, 1, -1, 1, -1, -1])

    def test_unchanged_branches(self):
        for kind in ("direct", "original"):
            with self.assertRaises(AssertionError):
                endpoints([kind], [-1], [1])

    def test_no_missing_answers_or_unknown_routes(self):
        with self.assertRaises(ValueError):
            endpoints(["depth"], [1], [0])
        with self.assertRaises(ValueError):
            endpoints(["fallback"], [1], [1])

    def test_charges_bound_to_image(self):
        row = dict(i=1, part="leg", sha="a")
        fee = dict(row, costs=dict(original=dict(q4=[8, 8], q8=[7, 9])))
        self.assertEqual(cost_vector(row, fee, "original"), [2, 16, 16])
        self.assertEqual(cost_vector(row, fee, "single"), [0, 0, 0])
        with self.assertRaises(ValueError):
            cost_vector(row, dict(fee, sha="b"), "single")
        fee["costs"]["original"]["q4"].pop()
        with self.assertRaises(ValueError):
            cost_vector(row, fee, "original")

    def test_two_independent_endpoint_repairs(self):
        switch, votes = endpoints(["depth", "restored"], [1, -1], [-1, 1])
        hit = (votes[[0]] == -1) & (votes[[1]] == 1)
        mean, order = additions(hit)
        np.testing.assert_array_equal(mean[0, :, 0], [0, 0.5, 0, 0.5])
        self.assertEqual(order.shape, (24, 4, 2))
        self.assertEqual(sum(order[:, 1, 0] == 1), 12)
        other, _ = independently(hit, np.ones((2, 2)), np.array([[0, 1]]), switch)
        np.testing.assert_array_equal(other, mean)

    def test_same_route_changes_both_endpoints(self):
        switch, votes = endpoints(["single", "single"], [1, -1], [-1, 1])
        hit = (votes[[0]] == -1) & (votes[[1]] == 1)
        other, _ = independently(hit, np.ones((2, 2)), np.array([[0, 1]]), switch)
        self.assertEqual(other[0, :, 1].tolist(), [0, 0, 1, 0])

    def test_interactions_do_not_cancel_silently(self):
        _, v = endpoints(["depth", "restored"]*2, [1, -1, 1, 1], [-1, 1, -1, -1])
        x = ((v[::2] == -1) & (v[1::2] == 1)).astype(int)
        row = nonlinear(x)["DR"]
        self.assertEqual(row, dict(positive=[1, 1], negative=[1, 1], net=[0, 0]))

    def test_third_order_impossible(self):
        with self.assertRaises(ValueError):
            expansion((np.arange(16)[None, :, None] & 7) == 7)

    def test_equal_prompt_uses_whole_denominator(self):
        _, v = endpoints(["single"]*3+["original"], [-1]*4, [1, 1, 1, -1])
        t = describe(v == 1, np.full(4, 9), np.array([0, 0, 0, 1]), v == -1)
        self.assertEqual(t["arms"]["S"]["hits"], [3, 3])
        self.assertEqual(t["arms"]["S"]["pct"], [50, 50])
        self.assertEqual(t["contributions"]["S"]["avg_pp"], [50, 50])
        self.assertIsNone(t["contributions"]["S"]["avg_ci95"])

    def test_split_prompt_failure(self):
        with self.assertRaises(ValueError):
            by_prompt(np.zeros((2, 16, 2)), [1, 1], np.array([1, 2]))

    def test_group_draw_matches_previous(self):
        x = np.array([1, 0, 1, -1, -1, 0])
        y = np.stack((x, -x), axis=1)
        group = np.array([5, 5, 6, 7, 9, 9])
        self.assertEqual(bounds(y[:, None, :], group)[0], estimate(y, group)["ci95"])

    def test_no_answers_before_seal(self):
        with patch("mq133_score.answers") as answer:
            with self.assertRaises(FileNotFoundError):
                main(Path("."), Path("."), Path("absent-mq133-seal"), "wrong", Path("unused"))
            answer.assert_not_called()

    def test_no_same_source(self):
        d = dict(group=np.zeros(2), part=np.array(["leg", "leg"]), prompt=np.zeros(2),
                 source=np.zeros(2), sha=np.arange(2))
        with self.assertRaises(ValueError):
            pair_panels(d, np.array([-1, 1]), None, np.array([[0, 1]]), True)

    def test_leg_negative_single_effect(self):
        _, v = endpoints(["single", "direct"], [-1, 1], [1, 1])
        hit = (v[[0]] == -1) & (v[[1]] == 1)
        t = describe(hit, np.array([5]), repeated=v[[0]] == v[[1]])
        self.assertEqual(t["arms"]["S"]["harm"], [1, 1])
        self.assertEqual(t["arms"]["S"]["repeated"], [1, 1])
        self.assertEqual(t["contributions"]["S"]["avg_pp"], [-100, -100])
