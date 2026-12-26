"""Check the MQ45 post hoc common-cluster contrast on synthetic groups.

Run unittest discovery with test_mq45*.py. No data files needed.
"""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mq45_single import gap, contrast


class SingleOrder(unittest.TestCase):
    def test_paired_cluster_gap(self):
        hand = np.tile([True, False], 8)
        groups = np.arange(16)//2
        delta = np.repeat(np.arange(8)/10, 2)+hand*.2
        result = gap(hand, delta, groups)
        np.testing.assert_allclose(result["ci"], [20, 20], atol=1e-10)

    def test_sign_and_weighting(self):
        hand = np.tile([True, False], 8)
        truth = np.tile([1, -1], 8)
        image = np.column_stack((truth, np.ones(16)))
        text = np.column_stack((-truth, -truth))
        stats = contrast(image, text, hand, truth, np.arange(16)//2)
        self.assertEqual(stats["hand"]["image"], 8.)
        self.assertEqual(stats["lower"]["image"], 4.)
        self.assertEqual(stats["gap"]["points"], 50.)
