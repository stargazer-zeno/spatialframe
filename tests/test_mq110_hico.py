"""Adversarial checks for frozen HICO transfer and audit."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq89_geometry import dilation
from mq110_audit import classify, overlap, wrist
from mq110_score import outcomes, transition
from mq110_select import canvas, pose_boxes, rank, recover, votes


class HicoTransfer(unittest.TestCase):
    def test_pose_coordinates_and_confidence(self):
        p = np.zeros((133, 3))
        for start, x in ((91, 80), (112, 10)):
            p[start:start+5] = [(x+j, j, .5) for j in range(5)]
        p[96:99] = [[0, 0, .4999], [100, 0, 1], [0, 60, .7]]
        self.assertEqual(pose_boxes(p, (100, 60)), [[80, 0, 84, 4], [10, 0, 14, 4]])
        p[91, 2] = .499
        self.assertEqual(pose_boxes(p, (100, 60)), [])
        p[91, 2] = .5
        p[112:117, 0] = 4
        self.assertEqual(pose_boxes(p, (100, 60)), [])

    def test_confidence_duplicate_and_clipping(self):
        row = dict(raw=[dict(label="wine glass", score=c, box=b) for c, b in
                        [(.43, [0, 20, 10, 90]), (.7, [-4, 20, 10, 80]), (.25, [1, 1, 8, 8])]],
                   boxes=[[0, 20, 10, 80]], rejected=dict(duplicate=1, score_or_label=1))
        self.assertEqual(recover(row, "wine_glass", [45, 80]), (row["boxes"], [.7]))
        row["boxes"] = []
        with self.assertRaisesRegex(ValueError, "NMS"):
            recover(row, "wine_glass", [45, 80])

    def test_canvas_preserves_aspect_ratio(self):
        self.assertEqual(canvas([0, 0, 200, 400], (200, 400)), [690, 0, 1230, 1080])
        self.assertEqual(canvas([0, 0, 1920, 1080], (1920, 1080)), [0, 0, 1920, 1080])

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "needs grid dilation")
    def test_confidence_penalized_by_gap(self):
        hands = [[0, 0, 10, 10], [0, 60, 10, 70]]
        boxes = [[15, 0, 30, 10], [0, 0, 8, 10]]
        for c, expected in ((.39, 0), (.4, 0), (.41, 1)):
            picks = rank(boxes, [.8, c], hands, (45, 80), dilation())
            self.assertEqual(picks, dict(F=0, N=1, O=1, G=1, P=expected))

    def test_unavailable(self):
        self.assertEqual(set(rank([], [], [], (45, 80), None).values()), {None})
        self.assertEqual(set(rank([[0, 0, 5, 5]], [.3], [], (45, 80), None).values()), {0})
        self.assertEqual(outcomes([], [], [1, 2, 3, 4], 1, 1), [(0, 1, 0)])

    def test_opposite_hand_order(self):
        p = np.zeros((133, 3))
        p[9:11] = [[8, 4, 1], [1, 5, 1]]
        scores = votes(p.tolist(), [[7, 3, 9, 6], [0, 3, 2, 6]], (10, 10))
        self.assertEqual(scores, dict(wrist=[-1, 1], tips=[-1, 1]))
        self.assertEqual(wrist([[1, 2, 1], [3, 2, 1]], [1, 0, 3, 4], 1), 1)

    def test_joint_is_same_candidate(self):
        target = [0, 0, 20, 10]
        self.assertTrue(overlap([0, 0, 10, 10], target))
        events = outcomes([[0, 0, 10, 10], [0, 0, 9, 10]], [1, -1], target, 1, -1)
        self.assertEqual(events, [(1, 0, 0), (0, 1, 0)])
        self.assertEqual(transition(*events), "10>01")
        self.assertEqual(np.max(events, axis=0).tolist(), [1, 1, 0])

    def test_partition(self):
        self.assertEqual(classify(False, True, True), "fallback")
        self.assertEqual(classify(True, False, False), "absent")
        self.assertEqual(classify(True, False, True), "pool")
        self.assertEqual(classify(True, True, True), "hit")


if __name__ == "__main__":
    unittest.main()
