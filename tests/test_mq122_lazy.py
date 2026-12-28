"""Check MQ122 on synthetic poses, forbidden tool reads, sparse replies and miss accounting."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq122_policy import dispatch, predict, FREE
from mq122_replay import run, one
from mq122_score import masks, transitions
from mq122_audit import recount


def forbidden(*_):
    raise AssertionError("unrequested access")


def leg():
    pts = np.zeros((133, 3))
    for j in (13, 15):
        pts[j], pts[j+1] = [75, 50, .9], [25, 50, .9]
    return pts


def dispatch_leg(pts, depth=forbidden, detect=forbidden, crop=forbidden, text="is in front of him"):
    return dispatch("Which leg "+text+"?", "leg", [100, 100], pts, depth, detect, crop)


class LazyTests(unittest.TestCase):
    def setUp(self):
        self.r = dict(i=4, kind="original", vote=0, order=-1)
        self.packet = dict(i=4, kind="original", tiles=1, tokens=[280, 290],
                           margins=[[0, 1], [3, -3], [1, -2]])
        self.single = dict(i=10, kind="single", vote=-1, order=1)

    def test_no_model_on_rule(self):
        for kind in FREE:
            self.assertEqual(predict(kind, 1, 1, forbidden).tolist(), [1, 1, 1])
        with self.assertRaises(ValueError):
            predict("single", 0, 1, forbidden)

    def test_geometry_beats_depth(self):
        pts = leg()
        pts[15, 1] = 25
        r = dispatch_leg(pts, text="is raised in front of him")
        self.assertEqual((r["kind"], r["vote"]), ("geometry", -1))

    def test_depth_reflection_and_side(self):
        maps = np.zeros((2, 100, 100))
        maps[0, :, 70:80] = maps[1, :, 20:30] = 1
        r = dispatch_leg(leg(), lambda: maps)
        self.assertEqual((r["use"]["depth"], r["kind"], r["vote"]), (2, "depth", -1))
        self.assertEqual(dispatch_leg(leg(), lambda: maps, text="is behind him")["vote"], 1)
        maps[1] = maps[0]
        r = dispatch_leg(leg(), lambda: maps)
        self.assertEqual((r["use"]["depth"], r["kind"], r["vote"]), (2, "original", 0))

    def test_ambiguous_question_preserves_pair(self):
        self.assertEqual(dispatch_leg(leg(), text="is about to step ahead")["kind"], "original")
        with self.assertRaises(ValueError):
            dispatch_leg(leg(), lambda: np.zeros((2, 50, 50)))

    def test_single_needs_no_depth_or_detection(self):
        pts = leg()
        pts[13] = 0
        r = dispatch_leg(pts)
        self.assertEqual((r["kind"], r["vote"]), ("single", 1))
        pts = np.zeros((133, 3))
        pts[91:96] = [25, 55, .7]
        r = dispatch("Which hand is raised?", "hand", [100, 100], pts, forbidden, forbidden, forbidden)
        self.assertEqual((r["kind"], r["vote"]), ("single", -1))

    def test_detection_failure_no_crop(self):
        pts = np.zeros((133, 3))
        r = dispatch_leg(pts, detect=lambda _: {"person": []})
        self.assertEqual((r["kind"], r["use"]["detector"], r["use"]["crop"]), ("direct", 1, 0))

    def test_only_crop_selected_person(self):
        pts = np.zeros((133, 3))
        rect = [10, 10, 90, 90]
        def detect(_):
            return {"person": [dict(box=rect, score=.9, label="person")]}
        def crop(j, box):
            self.assertEqual((j, list(box)), (1, rect))
            return leg()
        r = dispatch_leg(pts, detect=detect, crop=crop)
        self.assertEqual((r["kind"], r["order"], r["use"]["crop"]), ("restored", -1, 1))
        r = dispatch_leg(pts, detect=detect, crop=lambda *_: pts)
        self.assertEqual((r["kind"], r["use"]["crop"]), ("direct", 1))

    def test_sparse_order_and_tie(self):
        got = run([self.r, self.single], [self.packet])
        self.assertEqual(got, run([self.single, self.r], [self.packet]))
        self.assertEqual(got[4], ([-1, 0, 1], (570, 2, 2)))
        self.assertEqual(got[10], ([-1, -1, -1], (0, 0, 0)))
        self.assertEqual(one(dict(self.r, kind="direct", order=1),
                             dict(self.packet, kind="direct"))[1], (570, 2, 1))

    def test_reject_extra_missing_and_duplicate(self):
        for items in ([], [self.packet]*2, [self.packet, dict(self.packet, i=10)]):
            with self.assertRaises(ValueError):
                run([self.r, self.single], items)
        with self.assertRaises(ValueError):
            one(self.single, self.packet)

    def test_reject_bad_fields_ids_arms_and_costs(self):
        for changes in (dict(i=3), dict(kind="direct"), dict(gold=1), dict(tokens=[100, 300]),
                        dict(margins=[[0, 0]]), dict(margins=np.full((3, 2), np.nan))):
            with self.assertRaises(ValueError):
                one(self.r, dict(self.packet, **changes))

    def test_simultaneous_miss_includes_abstention(self):
        a = np.array([[1, -1, 1], [1, 1, 1], [-1, -1, -1]])
        b = np.array([[0, -1, -1], [-1, -1, -1], [1, 1, -1]])
        g = np.array([0, 0, 1])
        result = transitions(a, b, np.ones(3), g)
        self.assertEqual(result["new_from_hits"], [0, 1, 1])
        self.assertEqual(result["new_explicit"], 1)
        self.assertEqual(result["net_leave_one"], [-1, 2])
        recount({2}, {0, 1}, set(range(3)), result, g)
        with self.assertRaises(ValueError):
            recount({2}, {0, 1}, set(range(3)), dict(result, new=3), g)

    def test_frequency_is_diagnostic_only(self):
        rows = [dict(code="depth", support=False)]*12 + [dict(code="up", support=False)]
        q = ["Q "]*11+[" q", "other"]
        marks = masks(rows, q, list(range(13)), list(range(13)))
        self.assertEqual(marks["frequent"].tolist(), [True]*12+[False])
        self.assertFalse(marks["shared_source"].any())
        self.assertFalse(masks(rows[:11], q[:11], list(range(11)), list(range(11)))["frequent"].any())
