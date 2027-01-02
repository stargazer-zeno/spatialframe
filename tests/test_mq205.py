"""Synthetic labels for the MQ205 pairing, strata and person-level inference.

Run unittest discovery with test_mq205*.py. This module never opens real results.
"""
import unittest
import numpy as np
from mq205_score import groups
from mq205_stats import hit,interval,paired,section,classify,split,counts,compare


class Scoring(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[[1,1],[1,1]],[[1,1],[1,-1]],[[-1,1],[-1,1]]])
        self.z = np.stack([self.y[...,list(k)] for k in ((0,1),(1,0),(0,0),(1,1))])

    def test_conflicts(self):
        np.testing.assert_array_equal(classify(self.y),[0,1,2])
        m = split(self.y,groups(100*self.y[:,:,::-1]))
        np.testing.assert_array_equal(m["reverse"],[False,True,False])

    def test_match(self):
        s = section(self.z,self.y)
        self.assertEqual([row["all_four"] for row in s["methods"].values()],[3,1,1,1])
        self.assertEqual(s["matched_minus"]["swapped"]["gain"],2)
        self.assertEqual(s["axis_changes"]["body"]["net"],2)

    def test_missing(self):
        self.z[0,0,1,0] = 0
        t = counts(self.z[0],self.y)
        self.assertEqual([t[k] for k in ("all_four","incomplete","body_failed","camera_failed")],[2,1,1,0])

    def test_zero(self):
        self.y[0,1,1] = 0
        self.assertEqual(classify(self.y)[0],-1)
        self.assertFalse(hit(self.y,self.y)[0,1,1])

    def test_empty(self):
        t = section(self.z[:,:0],self.y[:0])
        self.assertEqual(t["methods"]["matched"]["all_four"],0)
        self.assertEqual(t["matched_minus"]["swapped"]["loss"],0)

    def test_threshold(self):
        g = groups(self.y[:,:,::-1]*np.array([100.,99.999,101.])[:,None,None])
        np.testing.assert_array_equal(g["other"],[False,True,False])

    def test_partition(self):
        x = np.array([True,True,True,False,False])
        y = np.array([False,False,True,True,False])
        self.assertEqual(paired(x,y),dict(gain=2,loss=1,net=1,both=1,neither=1))

    def test_block(self):
        d = np.zeros(130,int)
        d[:10] = 1
        v = interval(d)
        self.assertAlmostEqual(v["macro_pp"],100/13)
        self.assertEqual(v["uncertainty"]["p"],1.)
        self.assertEqual(v["people"],[1,12,0])

    def test_unanimous(self):
        z = np.repeat(self.z[:,1:2],130,axis=1)
        t = compare(z,z[0])["joint"]
        self.assertEqual(t["macro_pp"],100.)
        self.assertEqual(t["uncertainty"]["p"],2/8192)

    def test_wrong_body(self):
        self.y[1,0,0] = -1
        with self.assertRaises((ValueError,AssertionError)):
            split(self.y,groups(100*self.y[:,:,::-1]))

    def test_all_missed(self):
        t = counts(-self.y,self.y)
        self.assertEqual(t["four_wrong"],3)
        self.assertEqual(t["both_failed"],3)
