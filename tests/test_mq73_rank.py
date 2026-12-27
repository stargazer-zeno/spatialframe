"""Synthetic MQ73 ranking sanity checks. Run with unittest discovery."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq73_rank import classify


class Ranking(unittest.TestCase):
    def test_rejection_does_not_force_tie_resolution(self):
        v = np.zeros(15)
        v[-1] = 5
        v[0] = 4
        v[5] = 3
        x = classify(v, "foot", "down")
        self.assertTrue(x["reject"] and x["first_in_part"])
        self.assertFalse(x["first_except_reject"] or x["reference_first"])
        y = classify(v, "leg", "down")
        self.assertTrue(y["top_two_in_part"] and y["tied_in_part"])
        self.assertFalse(y["first_in_part"])
