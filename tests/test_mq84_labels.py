"""Known assignments for the post-score MQ84 label balance report."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq84_labels import summarize


class LabelBalance(unittest.TestCase):
    def test_swap_axis_and_gain(self):
        y = np.array([1, -1, -1, 1])
        h = np.array([-1, 1, -1, 1])
        alpha = np.array([-1, 1, 1, -1])
        arms = dict(N=alpha*h, L=-alpha*h, E=y, X=-np.ones(4))
        r = summarize(alpha, h, arms, y)
        self.assertEqual(r["total"]["net"], 0)
        self.assertEqual(r["agrees"]["gain"], 2)
        self.assertEqual(r["differs"]["harm"], 2)
        self.assertEqual(r["screen_left"]["net"], 0)
        self.assertEqual(r["body_right"]["n"], 2)
        self.assertEqual(r["swap_E_right"], 2)

    def test_unavailable_label(self):
        z = np.ones(1)
        with self.assertRaises(ValueError):
            summarize(z, z, {}, -z*0)
