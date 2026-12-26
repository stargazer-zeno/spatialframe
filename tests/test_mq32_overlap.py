"""Unit checks for the MQ32 all-pairs overlap requirement."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mirrorqa_subject_overlap import minimum


class TestOverlap(unittest.TestCase):
    def test_chaining(self):
        boxes = [(x, 0, x+10, 10) for x in (0, 3, 6)]
        self.assertGreater(minimum(boxes[:2]), .5)
        self.assertGreater(minimum(boxes[1:]), .5)
        self.assertEqual(minimum(boxes), .25)

    def test_single(self):
        self.assertEqual(minimum([(0, 0, 2, 2)]), 1.)
