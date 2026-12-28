"""Test consensus, missing detections, veto costs and group statistics for MQ137.

Run python -B -m unittest discover -s tests -p 'test_mq137*.py' -v.
Synthetic observations only. No training archives or model files.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq137_select import eligible, resolve, measure, scopes
from mq137_lock import replay, ARMS
from mq137_score import metrics, main, alternatives
from mq137_audit import raw_vote, evidence

same = np.testing.assert_array_equal


def legs(knees=True, tie=False):
    pts = [[0, 0, 0] for _ in range(133)]
    for i, y in enumerate([40, 30 if tie else 90, 40, 50]):
        pts[13+i] = [80 if i%2 == 0 else 15, y, .5 if knees or i >= 2 else .4]
    return pts


def bank():
    z = dict(people=np.array([1, 3, 2, 2, 9, 2]), pol=np.array([1, -1, 1, 1, 1, 0]),
             box=np.full(6, -1), ids=np.arange(6), direction=np.ones(6, bool))
    side = np.zeros((6, 8), int)
    kind = np.full((6, 8), "", "U10")
    for j, row in enumerate(([1], [1, 0, -1], [-1, -1], [1, 0])):
        side[j, :len(row)] = row
        kind[j, :len(row)] = ["pair" if s else "missing" for s in row]
    t = dict(live=np.arange(6) < 4, area=np.array([1, 3, 1, 2, -1, -1]), side=side, kind=kind)
    for arm, result, indices in (("S", [1, 0, 0, 0], [[0], [], [], []]),
                                 ("A", [1, -1, -1, 0], [[0], [2], [0], [1]]),
                                 ("C", [1, 0, -1, 0], [[0], [0, 1, 2], [0, 1], [0, 1]])):
        t[arm] = np.array([*result, 0, 0])
        t["ask_"+arm] = np.zeros_like(side, bool)
        for j, ix in enumerate(indices):
            t["ask_"+arm][j, ix] = True
    return dict(categories=np.full(6, 2)), z, t, np.tile([-1, 1], (6, 1)), np.tile([2, 20, 22, 1, 0, 1, 2, 0], (6, 1))


class People(unittest.TestCase):
    def test_overflow_and_unparsed_do_not_truncate(self):
        d, z, t, _, _ = bank()
        same(eligible(z["direction"], z["box"], z["pol"], z["people"]), t["live"])
        same(eligible(np.ones(5, bool), np.array([-1, 1, -1, -1, -1]), np.ones(5, int),
                      np.array([8, 1, 0, 9, 1])), [True, False, False, False, True])
        with self.assertRaises(ValueError):
            resolve("C", 9, -1, None)

    def test_exactly_one_same_answer_for_every_arm(self):
        for k in "SAC":
            self.assertEqual(resolve(k, 1, 1, lambda j: -1), (-1, [1]))

    def test_tied_largest_costs_no_pose(self):
        self.assertEqual(resolve("A", 3, -1, None), (0, []))
        self.assertEqual(resolve("S", 3, 2, None), (0, []))

    def test_largest_veto_not_substituted(self):
        called = []
        def choose(j):
            called.append(j)
            return [1, 0, 1][j-1]
        self.assertEqual(resolve("A", 3, 2, choose), (0, [2]))
        self.assertEqual(called, [2])

    def test_consensus_charges_every_veto(self):
        for values in ((0, -1, -1), (-1, 1, 1), (0, 0, 0), (1, 0, -1)):
            seen = []
            def ask(j):
                seen.append(j)
                return values[j-1]
            self.assertEqual(resolve("C", 3, 1, ask), (0, [1, 2, 3]))
            self.assertEqual(seen, [1, 2, 3])

    def test_body_side_and_negative_polarity(self):
        for pol in (1, -1):
            v = measure("Which leg is stepping forward?", legs(), (100, 100), "leg", pol)
            self.assertEqual(v, (pol, "pair"))
            self.assertEqual(v, raw_vote(legs(), (100, 100), "leg", pol))

    def test_height_only_and_paired_tie(self):
        for pts, expected in ((legs(False), (-1, "height")), (legs(tie=True), (0, "tie"))):
            self.assertEqual(measure("Which leg is behind?", pts, (100, 100), "leg", -1), expected)
            self.assertEqual(raw_vote(pts, (100, 100), "leg", -1), expected)

    def test_overlap_and_unanimous_are_separate(self):
        _, z, t, _, _ = bank()
        m = scopes(z, t)
        same(np.flatnonzero(m["both"]), [1])
        same(np.flatnonzero(m["unanimous"]), [2])
        same(np.flatnonzero(m["missing_only"]), [3])
        same(np.flatnonzero(m["barred"]), [4, 5])


class Bills(unittest.TestCase):
    def test_refusal_cost_and_unchanged_baseline(self):
        args = bank()
        votes, bills = replay(*args)
        same(bills["C"][1], [2, 20, 22, 1, 0, 1, 2, 3])
        same(bills["C"][2], [0, 0, 0, 1, 0, 1, 2, 2])
        same(bills["A"][3], [2, 20, 22, 1, 0, 1, 2, 1])
        same(votes["C"][1], [-1, 1])
        same(votes["A"][1], [-1, -1])
        same(bills["S"][1:], args[-1][1:])
        same(votes["E"], args[-2])

    def test_unpaid_observation(self):
        args = bank()
        args[2]["ask_C"][1, 2] = False
        with self.assertRaises(ValueError):
            replay(*args)

    def test_no_extra_boxes_or_original_pose(self):
        for k in ("unused", "duplicate"):
            args = bank()
            if k == "unused":
                args[2]["ask_A"][4, 1] = True
            else:
                args[-1][0, 7] = 1
            with self.assertRaises(ValueError):
                replay(*args)


class Statistics(unittest.TestCase):
    def test_seal_before_answers(self):
        with patch("mq137_score.seal", side_effect=ValueError), patch("mq137_score.answers") as read:
            with self.assertRaises(ValueError):
                main(None, None, None, None, Path("."), "bad", None)
            read.assert_not_called()

    def test_candidate_set_is_not_accuracy(self):
        v = np.array([[0, 0], [1, 0], [1, -1], [1, 1]])
        y = np.array([1, 1, -1, -1])
        fail = np.array([0, 1, 1, 0], bool)
        table = alternatives(v, y, fail)
        self.assertEqual(table["all"], dict(n=4, empty=1, only_wrong=1, only_correct=1, both=1))
        self.assertEqual(table["both_wrong_E"], evidence(v, y, fail))

    def test_duplicate_group_effect(self):
        h = {k: np.ones((3, 2), bool) for k in ARMS}
        h["E"][:2] = False
        h["A"][-1] = False
        ids = np.array([1, 1, 2])
        row = metrics(h, ids, ids)["comparisons"]["A-E"]
        same(row["net"], [1, 1])
        same(row["prompt_pp"], [0, 0])
        same(row["drop_group_range"], [[-1, -1], [2, 2]])
        self.assertEqual((row["recovered"], row["introduced"]), (2, 1))

    def test_one_group_no_interval(self):
        h = {k: np.ones((1, 2), bool) for k in ARMS}
        row = metrics(h, np.array([1]))["comparisons"]["S-E"]
        self.assertIsNone(row["ci95"])
        self.assertIsNone(row["drop_group_range"])


if __name__ == "__main__":
    unittest.main()
