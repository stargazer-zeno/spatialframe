"""Synthetic exercises for MQ179, including ties and opposing noun effects.

python -B -m unittest discover -s tests -p 'test_mq179_stats.py' -v
"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq179_stats as s
from mq179_readout import changes
from mq179_audit import check_dist,region


def toy(v,groups=None):
    n = len(v)
    g = np.arange(n) if groups is None else groups
    return s.summarize(v==1,v,v.astype(float),g,True)


class Statistics(unittest.TestCase):
    def test_anchor(self):
        v = np.array([[1,-1,0],[-1,1,0]])
        x = s.matches(v,np.array([1,-1]),np.array([True,False]))
        np.testing.assert_array_equal(x,[[True,False,False],[False,True,False]])

    def test_anchor_reject(self):
        with self.assertRaises(ValueError):
            s.matches(np.ones(2),np.array([0,1]),np.array([True,False]))

    def test_vote_reject(self):
        with self.assertRaises(ValueError):
            s.matches(np.array([2,0]),np.ones(2),np.ones(2,bool))

    def test_cells(self):
        v = np.ones((2,6,4),int)
        v[0,3,1] = -1
        v[1,4,1] = -1
        a = toy(v)["R"]
        self.assertEqual((a["Q"]["net"],a["G"]["net"],a["interaction"],a["vs_L"]),(1,-1,2,2))
        self.assertEqual(a["noun_changed"],[0,1,1])
        self.assertEqual(a["vs_O"],[0,1,1,0])

    def test_bounds(self):
        v = np.ones((3,6,4),int)
        v[:,2:,0] = [-1,1,1,-1]
        v[:,2:,1] = [1,-1,-1,1]
        x = toy(v)["R"]
        self.assertEqual(x["vs_L"],12)
        self.assertEqual(x["contrast"]["pp"],400)
        self.assertEqual(x["images"],[3,0,0])
        self.assertEqual(x["contrast"]["p"],.25)

    def test_zero(self):
        x = toy(np.ones((3,6,4),int))["R"]
        self.assertEqual(x["contrast"]["p"],1.)
        self.assertEqual(x["contrast"]["interval_pp"],[0.,0.])
        self.assertEqual(x["groups"],[0,3,0])

    def test_anchors_irrelevant_to_delta(self):
        v = np.ones((5,6,4),int)
        v[:,:2,1] = -1
        x = toy(v)["R"]
        self.assertEqual(x["net"],[-5,-5,0,0,0,0])
        self.assertEqual(x["vs_L"],0)

    def test_cluster(self):
        v = np.ones((4,6,4),int)
        v[:3,3,1] = -1
        v[3,2,1] = -1
        x = toy(v,np.array([2,2,2,7]))["R"]
        self.assertEqual(x["macro_pp"],0.)
        self.assertEqual(x["contrast"]["pp"],50.)
        self.assertEqual(x["contrast"]["leave_pp"],[-100.,100.])
        self.assertEqual(x["groups"],[1,0,1])

    def test_cancelling(self):
        v = np.ones((4,6,4),int)
        v[0,3,1] = -1
        v[1,2,1] = -1
        x = toy(v,np.array([2,2,0,1]))["R"]
        self.assertEqual(x["images"],[1,2,1])
        self.assertEqual(x["contrast"]["active"],0)

    def test_group_counts(self):
        d = np.array([4,-2,0,0,2,-1,2,-2])
        g = np.array([0,0,1,2,3,4,4,4])
        check_dist(d,g,s.grouped(d,g),region(g))

    def test_ties(self):
        v = np.ones((3,6,4),int)
        v[1,2,1] = 0
        v[0,3,1] = 0
        x = toy(v)["R"]
        self.assertEqual(x["empty"],[0,0,1,1,0,0])
        self.assertEqual(x["Q"]["changed"],2)
        self.assertEqual(x["Q"]["margin_C_vs_T"],[1,1,1])
        self.assertEqual(changes(v)["position_Q"]["R"],dict(same=1,opposite=0,unresolved=2))

    def test_bad_axes(self):
        with self.assertRaises(ValueError):
            changes(np.ones((4,5,4)))

    def test_signed_evidence(self):
        t = np.array([[1,1,-1,-1,-1,-1]])
        a = np.array([[1.,1.,-.25,-.75,-.5,-.5]])
        v = s.paired((t==1).astype(int),t,a,2,3)
        self.assertEqual((v["changed"],v["net"],v["margin_C_vs_T"]),(0,0,[1,0,0]))
