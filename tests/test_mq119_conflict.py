"""Run via unittest to check single-wrist geometry, budgets and exact controls."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq119_select import classify, select
from mq119_decode import construct, budgets
from mq119_score import target, groups, control
from mq119_audit import independently_choose, check_overlap


class ConflictTests(unittest.TestCase):
    size = [50, 50]
    hands = [[40, 5, .5], [10, 5, .3]]
    boxes = [[9, 4, 11, 6]]

    def test_anatomy_is_not_screen_order(self):
        self.assertEqual(classify(-1, self.size, self.hands, self.boxes, 0), "conflict")
        self.assertEqual(classify(1, self.size, self.hands[::-1], self.boxes, 0), "conflict")
        row = dict(size=self.size, wrists=self.hands, person=[1, 1, 45, 45], boxes=self.boxes,
                   state=-1, top=0)
        self.assertEqual(independently_choose(row, row), "conflict")

    def test_no_decision(self):
        for hands, boxes, top, kind in (
                (self.hands, [], None, "no_box"), (self.hands, self.boxes, None, "score_tie"),
                (self.hands, [[24, 4, 26, 6]], 0, "distance_tie"),
                ([self.hands[0], [40, 7, .2]], self.boxes, 0, "same_x"),
                ([self.hands[0], [4, 50, .1]], self.boxes, 0, "outside")):
            self.assertEqual(classify(-1, self.size, hands, boxes, top), kind)

    def test_rectangle_before_center(self):
        # First hand is closer to the long box but farther from its center.
        self.assertEqual(classify(-1, self.size, [[48, 2, .7], [25, 7, .1]], [[2, 1, 48, 2]], 0), "agree")
        self.assertEqual(classify(-1, self.size, self.hands, [[0, 1, 41, 10]], 0), "conflict")

    def test_matching_quota_and_ties(self):
        r = [dict(name="object", kind=k, sha=s, state=1, confidence=c) for k, s, c in
             (("conflict", "c", .7), ("agree", "a", .5), ("conflict", "b", .7), ("no_box", "d", .6))]
        self.assertEqual(select(r, 1)["review_low"], 0)
        self.assertEqual([x["sha"] for x in r if x["review"]], ["b"])
        self.assertEqual([x["sha"] for x in r if x["wide"]], ["a", "b"])
        self.assertEqual(select(r, 4)["review"], 2)
        self.assertEqual(select([], 4)["review"], 0)

    def test_target_threshold_is_inclusive(self):
        r = dict(wrists=self.hands, sha="image", boxes=[[0, 0, 3, 2], [0, 0, 2, 2]], top=1)
        ref = dict(wrists=self.hands, sha="image", obj=[0, 0, 4, 2])
        self.assertTrue(check_overlap(r["boxes"][1], ref["obj"]))
        self.assertEqual(target(r, ref), "top")
        r["top"] = None
        self.assertEqual(target(r, ref), "alternative")
        self.assertEqual(target(r, dict(ref, obj=None)), "unknown")

    def example(self):
        rows = [dict(kind=kind, sha=str(i), state=1, confidence=.6+i/10,
                     panel="source", name="a" if i < 2 else "b", selected=i == 0)
                for i, kind in enumerate(("agree", "conflict", "no_box"))]
        select(rows, 1)
        old = {k: np.array([r[k] for r in rows]) for k in ("sha", "state", "panel", "name")}
        old.update(single=np.ones(3, bool), S=np.ones((3, 2), int), S_tokens=np.zeros((3, 2), int),
                   D=np.array([[1, 1], [1, -1], [0, -1]]), D_tokens=np.full((3, 2), 20),
                   C=np.ones((3, 2), int), C_tokens=np.array([[20, 20], [0, 0], [0, 0]]))
        return construct(old, rows)

    def test_cost_distinct_from_vote_change(self):
        d = self.example()
        b = budgets(d, d["single"])
        self.assertEqual((b["R"]["inputs"], b["R"]["detector"], b["R"]["changes"]), (2, 3, [0, 1]))
        self.assertEqual((b["G"]["inputs"], b["G"]["changes"]), (0, [1, 1]))
        self.assertEqual(d["R"][2].tolist(), [1, 1])

    def test_exact_choices_keep_unchanged_images(self):
        d = self.example()
        r = control(d, np.array([1, -1, 1]), d["single"], "R")
        self.assertEqual(r["eligible"]["q8"]["counts"], {"0": "1", "1": "1"})
        self.assertEqual(r["eligible"]["q4"]["counts"], {"0": "2"})
        self.assertEqual(r["single"]["q8"]["counts"], {"-1": "1", "0": "1", "1": "1"})
        self.assertEqual(r["tier"]["allocatable"], 0)
        with self.assertRaises(ValueError):
            groups(d, d["single"], d["single"], "eligible")
