"""Synthetic MQ201 error and paired-decision checks. Use unittest discovery."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq201_stats import distance,precision,transition,metrics


class TestStats(unittest.TestCase):
    def test_side(self):
        ref = np.array([[[2.,1],[3.,1]]])
        e,s = distance(ref[:,::-1],ref)
        self.assertTrue(s[0])
        self.assertEqual(e[0],1.)

    def test_tie(self):
        p = np.zeros((2,2,2))
        e,s = distance(p,p+1)
        self.assertFalse(s.any())
        self.assertEqual(precision(e,s,e,np.ones(2,bool))["tied"],2)

    def test_zero(self):
        z = np.array([0,1])
        self.assertIsNone(precision(z,z,z,z<0)["mean"])

    def test_motion(self):
        b = np.array([1,1,0,-1])
        t = transition(b,-b,np.ones(4),np.array([-1,0,0,1]),b!=0)
        self.assertEqual(t["better"]["loss"],1)
        self.assertEqual(t["worse"]["gain"],1)
        self.assertEqual(t["equal"]["n"],1)

    def test_reject(self):
        y = np.ones((3,2),int)
        p = np.array([[1,0],[1,1],[1,-1]])
        m = metrics(p,y,y,np.array([0,0,1]))
        self.assertEqual((m["both"],m["loss"],m["common"]),(1,2,2))
        self.assertEqual(m["macro_pp"],-75.)
