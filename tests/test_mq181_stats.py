"""Synthetic tests for MQ181 historical replay. Use unittest discover -s tests."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq181_stats import replay, changes, grouped


class Archive(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[[0,1,-1],[1,0,1]],[[-1,0,-1],[1,-1,0]]])
        self.y = np.array([-1,1])[:,None,None]
        self.ok = self.v==self.y

    def test_first_wrong(self):
        new = -self.v
        np.testing.assert_array_equal(replay(self.v,self.ok,new),new==self.y)

    def test_skips_zero(self):
        np.testing.assert_array_equal(replay(self.v,self.ok,self.v),self.ok)

    def test_no_anchor(self):
        with self.assertRaises(ValueError):
            replay(self.v*0,self.ok,self.v)

    def test_missing_cannot_hit(self):
        self.ok[0,0,0] = True
        with self.assertRaises(AssertionError):
            replay(self.v,self.ok,self.v)

    def test_conflict(self):
        self.ok[0,1,0] = True
        with self.assertRaises(AssertionError):
            replay(self.v,self.ok,self.v)

    def test_balanced(self):
        a,b = self.ok[:,0],self.ok[:,1]
        self.assertEqual(changes(a,b),dict(gain=[0,0,1],loss=[1,0,0]))

    def test_linked(self):
        out = grouped(np.array([1,-1,0]),np.array([0,0,1]))
        self.assertEqual((out["active"],out["p"]),(0,1))
