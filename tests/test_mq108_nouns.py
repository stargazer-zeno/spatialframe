"""Unit checks for blind contact routing. Run unittest discover with test_mq108_nouns.py."""
import importlib.util
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq108_read import decide, output_regions, routing
from mq108_score import object_flags, kind, resolve
from mq108_route import random_reference

CV = importlib.util.find_spec("cv2") is not None
LEFT, RIGHT = [0, 0, 32, 32], [160, 0, 192, 32]


class Nouns(unittest.TestCase):
    def test_word_classes(self):
        self.assertEqual([kind(s) for s in ("onion", "cutting board", "hob/cooktop/stovetop")],
                         ["single", "compound", "slash"])

    def test_never_recover_later(self):
        row = dict(boxes=[LEFT, RIGHT], raw=[dict(box=LEFT), dict(box=RIGHT)])
        flags, reason = object_flags(row, RIGHT)
        self.assertTrue(flags["pool"] and not flags["first"])
        self.assertEqual(reason, "later_only")
        row["boxes"] = []
        self.assertEqual(object_flags(row, RIGHT)[1], "filtered")
        self.assertEqual(object_flags(dict(boxes=[], raw=[]), RIGHT)[1], "no_decoded_box")

    def test_wrong_object_veto(self):
        r = dict(regions=dict(local=[LEFT, RIGHT], same=[LEFT, RIGHT], arm=[]),
                 obs=dict(local=dict(votes={"S": 1}), same=dict(votes={"S": 1}), arm=dict(votes={"S": 0})))
        p, reason, possible = resolve(r, [LEFT, RIGHT], 1, False)
        self.assertEqual((p["joint"]["local_S"], p["strict"]["local_S"], p["hand"]["local_S"],
                          reason, possible), (0, 0, 1, "object", False))

    def test_no_label_fallback(self):
        self.assertEqual(set(decide(None, [LEFT, RIGHT], None)["votes"].values()), {0})
        self.assertFalse(routing(decide(LEFT, [], None))["eligible"])

    def test_coverage_gate(self):
        self.assertEqual(routing(dict(den=[2, 4], values=[[8, 1, 3]])),
                         dict(eligible=True, ask=True, margin=.25))
        for x in ((0, 1), (1, 0), (0, 0)):
            self.assertFalse(routing(dict(den=[2, 4], values=[[8, *x]]))["ask"])

    def test_without_replacement(self):
        ii = np.array([[0, 1], [2, 3], [4, 4]])
        a = np.array([[0, 0], [0, 1], [1, 1]], bool)
        b = np.array([[1, 1], [1, 0], [1, 1]], bool)
        for k in range(5):
            expected = np.mean([np.where(np.isin(ii, c), b, a).all(axis=1).sum()
                                for c in combinations(range(4), k)])
            self.assertAlmostEqual(random_reference(a, b, ii, 4, k, 50)["exact"], expected)
        with self.assertRaisesRegex(ValueError, "sampling"):
            random_reference(a, b, ii, 4, 5, 10)

    @unittest.skipUnless(CV, "requires OpenCV")
    def test_empty_sam_only_uses_detected_object(self):
        obs = decide(LEFT, [LEFT, RIGHT], np.zeros((270, 480), np.uint8))
        self.assertEqual(set(obs["votes"].values()), {-1})

    @unittest.skipUnless(CV, "requires OpenCV")
    def test_slot_identity(self):
        r = output_regions([RIGHT, LEFT], [[0, 0, 90, 33]])
        self.assertEqual(r["same"], [[0, 0, 90, 33], RIGHT])
        self.assertEqual(r["local"], [LEFT, RIGHT])
        self.assertEqual(r["arm"], [])
