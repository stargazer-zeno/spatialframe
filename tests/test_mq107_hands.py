"""Unit checks for MQ107. Run unittest discover with test_mq107_hands.py."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq107_read import select, read
from mq107_score import match, convert
from mq89_geometry import dilation, simple

CV = importlib.util.find_spec("cv2") is not None
L, R = [0, 0, 40, 40], [120, 0, 160, 40]


class Assignment(unittest.TestCase):
    def test_swapped(self):
        slots, order = match([R, L], [L, R])
        self.assertEqual((slots, order), ([1, -1], -1))
        self.assertEqual(convert(dict(B=1, C=-1, S=0), slots), dict(B=-1, C=1, S=0))

    def test_single_is_not_pair(self):
        self.assertEqual(select([]), ([], "none"))
        self.assertEqual(select([L]), ([], "single"))
        self.assertEqual(select([R, R]), ([], "tie"))
        self.assertEqual(match([], [L, R]), ([0, 0], 0))

    def test_iou_boundary(self):
        self.assertEqual(match([[0, 0, 20, 40], R], [L, R]), ([-1, 1], 1))
        self.assertEqual(match([[0, 0, 19, 40], R], [L, R]), ([0, 1], 0))
        self.assertEqual(match([L, L], [L, R]), ([-1, -1], 0))

    def test_ambiguous_reference(self):
        self.assertEqual(match([L, R], [L, L]), ([0, 0], 0))

    @unittest.skipUnless(CV, "needs OpenCV")
    def test_ignore_third_box(self):
        hands, status = select([R, L, [44, 3, 60, 30]])
        self.assertEqual((hands, status), ([L, R], "valid"))

    @unittest.skipUnless(CV, "needs OpenCV")
    def test_component_rectangle(self):
        m = np.zeros((270, 480), np.uint8)
        m[3:10, 3:10] = np.eye(7, dtype=np.uint8)
        m[20, 20] = 1
        count, (r, c, v) = simple(m)
        self.assertEqual((count, int(r.sum()), int(c.sum()), int(v.sum())), (2, 324, 50, 8))

    @unittest.skipUnless(CV, "needs OpenCV")
    def test_vote_and_absence(self):
        m = np.zeros((270, 480), np.uint8)
        m[:10, :10] = 1
        self.assertEqual(set(read(R, [], m, dilation())["votes"].values()), {0})
        votes = read(R, [L, R], m, dilation())["votes"]
        self.assertEqual(votes, dict(B=1, D=1, R=-1, C=-1, V=-1, S=-1))
        with self.assertRaisesRegex(ValueError, "empty"):
            read(R, [L, R], m*0, dilation())
