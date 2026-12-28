"""Check MQ108 live call triggers and exact IoU cutoffs with synthetic boxes."""
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq108_check import object_ok
from mq108_live import before
from mq89_geometry import dilation


class LiveTrigger(unittest.TestCase):
    def test_object_threshold(self):
        truth = [10, 10, 40, 70]
        self.assertFalse(object_ok(None, truth))
        self.assertTrue(object_ok([10, 10, 25, 70], truth))
        self.assertFalse(object_ok([10, 10, 24, 70], truth))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "needs OpenCV")
    def test_real_call_from_boxes_alone(self):
        local = [[0, 0, 40, 40], [120, 0, 160, 40]]
        kernel = dilation()
        self.assertEqual(before(None, local, kernel), (False, 0))
        self.assertEqual(before(local[0], local, kernel), (False, -1))
        self.assertEqual(before([0, 0, 160, 40], local, kernel), (True, 0))
        self.assertEqual(before([75, 0, 85, 40], local, kernel), (False, 0))
