"""Synthetic checks for the fixed-weight MQ21 supplemental contrasts.

Usage: python -B -m unittest discover -s tests -p 'test_mq21_fixed.py' -v.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq21_fixed import Cluster, contrasts, native, summarize


class FixedStrength(unittest.TestCase):
    def test_order_sides(self):
        letters = np.array([[[4,3],[7,9]],[[1,5],[2,1]]])
        np.testing.assert_array_equal(native(letters),[[-1,-2],[4,1]])
        np.testing.assert_array_equal(native(letters+7),native(letters))

    def test_equal_effects_cancel(self):
        v = contrasts(3.,1.,1.)
        self.assertEqual(v["hand"],5.)
        self.assertEqual(v["neighbor"],5.)
        self.assertEqual(v["local"],3.)
        self.assertEqual(v["reverse"],3.)
        self.assertEqual(v["five"],7/5)

    def test_guidance_and_local_sign(self):
        v = contrasts(2.,-1.,3.)
        self.assertEqual(v,dict(original=2.,hand=5.,neighbor=1.,local=6.,reverse=-2.,five=1.2))

    def test_paired_hits_and_zeros(self):
        o = np.array([[-1.,1.],[1.,1.],[1.,1.],[-1.,0.]])
        c = np.array([[-2.,-1.],[0.,1.],[2.,1.],[-1.,-1.]])
        result = summarize(contrasts(o,o,c),np.array([-1.,1.,1.,-1.]),Cluster(["a","b","b","c"]))
        self.assertEqual(result["local"]["ties"],1)
        diff = result["local"]["vs_original"]
        self.assertEqual((diff["gains"],diff["losses"],diff["delta_pp"]),(2,1,25.))
