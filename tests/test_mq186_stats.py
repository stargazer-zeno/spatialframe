"""MQ186 diagnostic counting and overlap tests. Use unittest discover -s tests."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq186_stats import quality, intersect, summarize, same


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([[1,-1],[-1,-1],[1,1]])
        self.p = np.array([[[1,1],[-1,1]],[[-1,-1],[1,-1]],[[1,0],[1,1]]])
        self.body = np.array([[True,True],[False,True],[True,True]])

    def summary(self,k):
        return summarize(self.p,self.truth,self.body,k)

    def test_missing(self):
        q = quality(np.array([0,-1,1]),np.ones(3))
        self.assertEqual((q["missing"],q["wrong"],q["correct"]),(1,1,1))

    def test_reference(self):
        with self.assertRaises((ValueError,AssertionError)):
            quality(np.array([1]),np.array([0]))

    def test_pair(self):
        t = self.summary(np.ones(3,bool))
        same(t["single"],[5,4])
        same(t["both"],[2,1])
        same(t["joint"],[2,0])

    def test_flip(self):
        t = self.summary(np.ones(3,bool))
        same(t["loss"],[0,2])
        same(t["gain"],[0,1])

    def test_empty(self):
        t = self.summary(np.zeros(3,bool))
        same(t["single"],[0,0])
        self.assertEqual(t["times"],0)

    def test_common(self):
        t = self.summary(np.ones(3,bool))
        same(t["common"],[3,2])
        same(t["common_C"],[2,1])
        same(t["common_method"],[2,1])

    def test_touch(self):
        self.assertFalse(intersect(np.array([0,5,0,5]),np.array([1,3,5,7])))

    def test_overlap(self):
        self.assertTrue(intersect(np.array([0,5,0,5]),np.array([1,3,4,7])))
