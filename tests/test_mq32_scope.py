"""Verify the post-hoc same-class object inventory used by MQ32."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mirrorqa_subject_scope import inventory


class Scope(unittest.TestCase):
    def test_all_verbs(self):
        codes = {1: ("dog", "hold"), 2: ("dog", "no_interaction"), 3: ("cat", "hold")}
        rows = [dict(hoi_id=i, object_bbox=[x, 3, 10, 11])
                for i, x in [(1, 0), (1, 0), (2, 0), (2, 1), (3, 1)]]
        boxes = inventory(codes, rows)
        self.assertEqual(len(boxes["dog"]), 2)
        self.assertEqual(len(boxes["cat"]), 1)
