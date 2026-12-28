"""Synthetic checks for MQ135 box selection, measurements, fallbacks and effects.

Run python -B -m unittest discover -s tests -p 'test_mq135*.py' -v.
Uses fabricated coordinates only and requires no training archives or weights.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq135_select import choices, observe
from mq135_lock import dispatch
from mq135_score import main, metrics, lock
from mq135_audit import area_winner, high


def image():
    boxes = [[0,0,500,800], [10,10,110,220], [130,100,490,700]]
    return dict(boxes=boxes, joints=np.zeros((3, 133, 3)),
                det=dict(person=[dict(label="person", score=s, box=b)
                                 for s, b in zip((.99, .8), boxes[1:])]))


def no_read(_):
    raise AssertionError("unscheduled pose read")


class ControlTests(unittest.TestCase):
    def test_largest_uses_area_and_preserves_question_rejection(self):
        q, a, n = choices("Which leg is lifted?", image(), (500, 800))
        self.assertEqual((q, a, n), (None, 2, 2))
        self.assertEqual(dispatch("AG", False, True, -1, a, no_read), (0, True, []))

    def test_unique_area(self):
        self.assertEqual(area_winner(image()["boxes"], 2), 2)
        self.assertIsNone(area_winner([[0,0,50,50], [0,0,4,5], [10,10,15,14]], 2))
        self.assertIsNone(area_winner([], 9))

    def test_box_order_binding(self):
        x = image()
        x["boxes"][1], x["boxes"][2] = x["boxes"][2], x["boxes"][1]
        with self.assertRaises(ValueError):
            choices("Which leg is lifted?", x, (500, 800))

    def test_supported_and_unrestricted_heights(self):
        p = np.zeros((133, 3))
        p[15:17] = [[100, 400, .7], [10, 395, .7]]
        self.assertEqual(observe("Which leg is lifted?", p, (500, 800)).tolist(), [0, 0, 1])
        p[16,1] = 300
        self.assertEqual(observe("Which leg is lifted?", p, (500, 800)).tolist(), [1, 1, 1])
        self.assertEqual(observe("Which leg is in front?", p, (500, 800)).tolist(), [0, 0, 1])

    def test_height_tie_or_missing(self):
        p = np.zeros((133, 3))
        p[15:17] = [[1, 201, .5], [2, 201, .5]]
        self.assertEqual(high(p, (500, 800), "leg"), 0)
        p[16] = [2, 222, .49]
        self.assertEqual(high(p, (500, 800), "leg"), 0)

    def test_heel_and_toes(self):
        p = np.zeros((133, 3))
        p[17:23] = [[10, 50, .7], [9, 150, .9], [5, 130, .6],
                    [70, 80, .7], [71, 20, .1], [68, 130, .9]]
        self.assertEqual(high(p, (500, 800), "foot"), 1)
        self.assertEqual(observe("Which foot is raised?", p, (500, 800))[-1], 1)

    def test_no_rule_skips_extra_pose(self):
        self.assertEqual(dispatch("AG", True, False, 2, 1, no_read), (0, False, []))
        self.assertEqual(dispatch("AH", False, False, 2, 1, no_read), (0, True, [2]))

    def test_free_height_requests_on_non_geometric_questions(self):
        self.assertEqual(dispatch("QF", True, False, 2, 1, lambda j: 1), (1, True, [2]))

    def test_two_crop_fallback(self):
        for arm in ("AG", "AH", "AF"):
            self.assertEqual(dispatch(arm, False, True, 1, 2, lambda j: 0), (0, True, [1, 2]))
            self.assertEqual(dispatch(arm, True, True, 1, 2, lambda j: 0), (0, True, [2]))

    def test_same_box_is_not_double_billed(self):
        self.assertEqual(dispatch("AH", False, True, 2, 2, lambda j: 0), (0, True, [2]))

    def test_no_original_pose_access_when_alternative_works(self):
        seen = []
        def measure(j):
            seen.append(j)
            return -1
        self.assertEqual(dispatch("AG", False, True, 1, 2, measure), (-1, True, [2]))
        self.assertEqual(seen, [2])

    def test_area_tie_reverts_to_baseline(self):
        self.assertEqual(dispatch("AG", False, True, 2, -1, no_read), (0, True, [2]))

    def test_unsealed_does_not_read_answers(self):
        with patch("mq135_score.answers") as reader:
            with self.assertRaises(FileNotFoundError):
                main(Path("."), Path("."), Path("."), Path("absent-mq135-run"), "wrong", Path("unused"))
            reader.assert_not_called()

    def test_unbalanced_prompts(self):
        x = {k: np.zeros((3, 2), bool) for k in lock.ARMS}
        x["QG"][:2] = True
        t = metrics(x, np.zeros(3, int), np.array([1, 1, 2]))
        self.assertEqual(t["scores"]["QG"]["pct"], [50, 50])
        self.assertEqual(t["comparisons"]["QG-M"]["gain"], [2, 2])
        self.assertIsNone(t["comparisons"]["QG-M"]["ci95"])
        self.assertEqual(t["comparisons"]["QG-M"]["repaired_joint_failure"], 2)

    def test_empty_disagreement_group(self):
        self.assertEqual(metrics({}, []), dict(n=0, groups=0))
