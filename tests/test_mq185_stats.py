"""Test locked MQ185 readout, paired changes and group effects. Use unittest discover."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq185_check import HEADS, METHODS, differences, tools, same
from mq185_stats import compare, grouped, paired, replay, subset, NAMES


class Readout(unittest.TestCase):
    def read(self,valid=True):
        z = np.ones((13,2,len(HEADS)))
        z[0,0] = -30
        z[:,1,1] = 0
        return tools(z,np.array([1,-1]),np.array([True,valid]),np.array([-1,1]))

    def test_mean_then_sign(self):
        same(self.read()[0,:-1],1)

    def test_polarity(self):
        same(self.read()[:,-1],[-1,-1])

    def test_invalid(self):
        same(self.read(False)[1],0)
        self.assertEqual(self.read()[1,1],0)

    def test_bounds(self):
        t = np.ones((5,len(METHODS)),int)
        ans = np.repeat(t[...,None],3,axis=2)
        ans[:2,METHODS.index("D"),0] = -1
        effect = differences(ans,t,np.array([8,8,1,2,3]))["R-D"]
        self.assertEqual(effect["changed_groups"],1)
        same(effect["changed"],[2,0,0])
        same(effect["maximum_pp"],[40.,0.,0.])


class Hits(unittest.TestCase):
    def test_common(self):
        a,b = np.eye(3,dtype=bool),np.eye(3,dtype=bool)[::-1]
        v = np.array([1,0,-1])
        c = compare(a,b,v,np.array([1,1,0]))
        self.assertEqual((c["common"],c["common_gain"],c["common_loss"]),(1,1,0))
        same(c["gain"],[1,0,1])
        same(c["loss"],[1,0,1])

    def test_masks(self):
        with self.assertRaises((AssertionError,ValueError)):
            paired(np.ones((2,1)),np.ones((2,1)))

    def test_abstain(self):
        old = np.array([[[0,-1,1]]])
        same(replay(old,old==1,-old),-old==1)

    def test_inconsistent(self):
        a = np.array([[[1,-1,1]]])
        with self.assertRaises(AssertionError):
            replay(a,np.ones_like(a,bool),a)

    def test_group(self):
        g = np.array([0,1,1,2])
        s = grouped(np.array([1,-1,1,0]),g)
        self.assertEqual((s["active"],s["groups"],s["p"]),(1,3,1.))
        same(s["leave_pp"],[0.,50.])

    def test_fallback(self):
        h = np.zeros((2,len(NAMES),3),bool)
        t = np.zeros((2,len(METHODS)),int)
        h[0,:,0] = True
        s = subset(h,t,np.array([0,1]))
        self.assertEqual(s["methods"]["R"]["direct"],0)
        h[0,0,0] = False
        with self.assertRaises(AssertionError):
            subset(h,t,np.array([0,1]))
