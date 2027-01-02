"""Synthetic paired outcomes, support, signs and independent checks for MQ192."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from mq192_geometry import variants, same
from mq192_apply import classify
from mq192_stats import local, changes, outcomes, summarize, groups
from mq192_audit import countpair, partitions, scalar


class Paired(unittest.TestCase):
    def test_fallback(self):
        g = np.array([[True,False]])
        z = np.ones((22,1,2,8))
        x = np.zeros((22,1,2,2),int)
        p = classify(z,g,x)
        same(p[:,:,1],0)
        same(p[:,:,0],1)
        z[0,0,0,2] *= -1
        with self.assertRaises((ValueError,AssertionError)):
            classify(z,g,x)

    def test_y_mask(self):
        g = np.ones((1,2),bool)
        z = np.ones((22,1,2,8))
        x = np.ones((22,1,2,2),int)
        z[6,0,0,6] *= -1
        with self.assertRaises((ValueError,AssertionError)):
            classify(z,g,x)

    def test_paired_and_unresolved(self):
        p,y = np.ones((22,6,8),int),np.ones((6,8),int)
        p[0,0,2] = -1
        p[3,3,2] = 0
        mask = np.ones(3,bool)
        out = outcomes(p,y)
        z = summarize(out,mask)
        self.assertEqual(z["actual"][0],[2,2,1,1,2,1,2])
        self.assertEqual(z["over_C"],[3,2,0,1,2,2,2])
        self.assertEqual(countpair(out[1][:,:,2],out[2][:,:,2],0,3),z["actual"][0])

    def test_odd_or_zero_target(self):
        for n in (1,2):
            with self.assertRaises(ValueError):
                outcomes(np.zeros((22,n,8),int),np.zeros((n,8),int))

    def test_coupling_uses_stable_views(self):
        truth = np.array([[1,-1],[1,1],[1,-1],[1,1]])
        data = np.array([[1,1],[-1,-1],[-1,1],[0,-1]])
        t = local(np.repeat(data[None],6,axis=0),truth)
        same(t["opposite"]["rows"][0],[2,1,1])
        same(t["equal"]["rows"][0],[1,1,1])
        same(t["legs"][0],[1,6,1])

    def test_transition(self):
        s = np.ones((6,2,2),int)
        s[0] = [[0,-1],[1,1]]
        s[3] = [[1,1],[-1,0]]
        same(changes(s,np.ones((2,2),int))[0],[1,1,2,1,1])

    def test_disjoint(self):
        old = np.ones((8,2),int)
        new = old.copy()
        new[2,0] = 0
        new[4,0] = -1
        new[6] = [-1,0]
        a = np.array([1,0,1,0],bool)
        b = np.array([1,1,0,1],bool)
        same(partitions(old,new,a,b),[[1,0,0],[1,1,0],[1,0,1],[1,1,0]])

    def test_no_rows(self):
        m = np.array([False])
        z = np.ones((22,2,8),int)
        r = summarize(outcomes(z,z[0]),m)
        same(r["over_C"],0)
        d = local(np.empty((6,0,2),int),np.empty((0,2),int))
        self.assertEqual(d["opposite"]["views"],0)
        same(d["equal"]["rows"],0)

    def test_sign_ambiguity(self):
        self.assertEqual(scalar([1,1]),0)
        self.assertEqual(scalar([2,1]),-1)
        self.assertEqual(scalar([1,2,3,4,5,6,float("nan")]),0)
        self.assertEqual(scalar([1,2,3,4,5,6,1]),1)

    def test_strata(self):
        t = dict(person=np.array([0,1]),reverse=np.array([True,False]),same=np.zeros(2,bool),
                 frame_aligned=np.zeros(2,bool),frame_uncertain=np.ones(2,bool),
                 frame_conflict=np.zeros(2,bool))
        g = groups(t,"frame")
        same(g["reverse_not_aligned"],[1,0])
        same(g["other"],[0,1])
        self.assertNotIn("not_aligned",groups(t,"reference"))

    def test_global_support(self):
        s = np.ones((6,3,2),int)
        s[2,0,0] = 0
        s[3,0,1] = 0
        v = variants(s)
        same(v[16:,0,:],0)
        same(v[6,0],[1,0])
        same(v[10,0],0)
