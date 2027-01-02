"""Synthetic MQ209 tests for paired success and latent replacements.

Run unittest discovery with test_mq209.py. No input files or GPU required.
"""
import unittest
import numpy as np
from mq209_stats import interval,describe,intervene,events,masks
from mq205_score import groups


class Scoring(unittest.TestCase):
    def test_subject_scale(self):
        d = np.zeros(273,int)
        d[:21] = 1
        r = interval(d)
        self.assertEqual(r["people"],[1,12,0])
        self.assertAlmostEqual(r["macro_pp"],100/13)
        self.assertEqual(r["uncertainty"]["p"],1.)

    def test_exact(self):
        self.assertEqual(interval(-np.ones(273))["uncertainty"]["p"],2/8192)
        with self.assertRaises(ValueError):
            interval(np.zeros(272))

    def test_pair(self):
        y = np.ones((4,2,2),int)
        z = np.ones((7,4,2,2),int)
        z[1,:2,1,1] = -1
        z[0,2,1,0] = 0
        r = describe(z,y)
        self.assertEqual(r["changes"]["joint"]["net"],1)
        self.assertEqual(r["changes"]["camera"]["gain"],2)
        self.assertEqual(r["changes"]["body"]["loss"],1)
        self.assertEqual(r["methods"]["geometry"]["missing"],1)

    def test_empty(self):
        self.assertEqual(describe(np.empty((7,0,2,2)),np.empty((0,2,2)))["n"],0)
        self.assertFalse(events(np.zeros((7,3,2,2)),np.zeros((3,2,2))).any())

    def test_oracle(self):
        q = np.zeros((4,10,3))
        q[:,3,1] = -1
        q[:,5,0] = 1
        q[:,1,2] = 1
        pred = q.copy()
        pred[0,5,0] = -1
        pred[2,1,2] = -1
        r = intervene(pred,q,np.array([True,True,True,False]),np.ones((2,2,2),int))
        self.assertEqual(r["obtuse"],1)
        self.assertEqual(r["true_axis"]["both"],1)
        self.assertEqual(r["true_displacement"]["both"],0)
        self.assertEqual(r["both_true"]["single"],3)
        self.assertAlmostEqual(r["mean_degrees"],60)

    def test_strata(self):
        t = np.full((3,2,2),100.)
        t[0,1,0] = -100
        t[1,1,1] = 99
        r = masks(np.array([65,130,78]),groups(t))
        np.testing.assert_array_equal(r["reverse"],r["mq198"])
        np.testing.assert_array_equal(r["other"],r["mq205"])
        np.testing.assert_array_equal(r["same"],r["mq208"])
