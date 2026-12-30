"""Synthetic MQ153 probe tests. No image downloads, models, labels or CUDA calls."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq153_requests import hand_boxes, phrase
from mq153_coverage import coverage
from mq33_routing import suppressed


class NounProbe(unittest.TestCase):
    def test_only_positive_unambiguous_object_phrases(self):
        self.assertEqual(phrase("Which hand is holding the red cup?"), "red cup")
        self.assertEqual(phrase("Which hand is he carrying a book with?"), "book")
        for word in ("not holding the cup", "holding the left cup", "holding a hand",
                     "grasping an apple below", "holding a cup or bottle now"):
            self.assertIsNone(phrase("Which hand is "+word+"?"))
        self.assertIsNone(phrase("Which foot is holding a cup?"))

    def test_screen_order_preserves_pose_slots_but_no_box_from_wrist(self):
        pts = [[0, 0, 0] for _ in range(133)]
        for j, x in enumerate((40, 10)):
            for i in range(5):
                pts[91+21*j+i] = [x+i, 2+i, .5]
        trial = dict(joints=pts, left_index=1, size=[50, 50], evidence_verified=False)
        self.assertEqual(hand_boxes(trial), [[10, 2, 14, 6], [40, 2, 44, 6]])
        pts[91] = [50, 2, 1]
        pts[9] = [40, 4, 1]
        self.assertEqual(hand_boxes(trial), [])

    def test_ambiguous_multibox_and_strict_phrase(self):
        req = dict(sha="1", size=[40, 40], noun="red cup")
        pose = dict(sha="1", boxes=[[0, 0, 10, 10], [30, 0, 40, 10]])
        raw = [dict(label=s, box=b, score=v) for s, b, v in (
            ("red cup", [2, 2, 6, 6], .8), ("red cup", [2, 2, 6, 6], .7),
            ("red cup", [32, 2, 36, 6], .6), ("cup", [8, 8, 10, 10], .9))]
        boxes, rejected = suppressed(raw, req["noun"], req["size"])
        ans = dict(sha="1", raw=raw, boxes=[list(b) for b in boxes], rejected=rejected)
        result = coverage([req], [pose], [ans])
        for k in ("multiple", "first_disagrees", "usable", "duplicate", "shorter_label"):
            self.assertEqual(result[k], 1)
        self.assertEqual(result["pairs"], 4)
        with self.assertRaises(ValueError):
            coverage([req], [pose], [dict(ans, boxes=ans["boxes"][::-1])])

    def test_missing_hands_and_empty_result_remain_in_denominator(self):
        r = dict(sha="a", noun="cup", size=[40, 40])
        p = dict(sha="a", boxes=[])
        a = dict(sha="a", raw=[], boxes=[], rejected={})
        result = coverage([r], [p], [a])
        self.assertEqual(result["images"], 1)
        self.assertEqual(result["zero"], 1)
        self.assertEqual(result["usable"], 0)
        with self.assertRaises(ValueError):
            coverage([r], [p], [dict(a, sha="different")])
