"""Exercise answer transfer, negative controls, and the two-axis diagnostic."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from numpy.testing import assert_array_equal as same
from mq181_check import restore
from mq196_lock import assign, NAMES, recount
from mq196_score import shuffle, stratum, partitions
from mq196_skeleton import tally


class Checks(unittest.TestCase):
    def setUp(self):
        self.b = np.array([1,-1,1])
        self.c = np.array([-1,1,1])
        self.q = np.array([1,0,0])
        self.f = np.array([-1,1,0])
        self.m = np.array([[2,-1],[-2,1],[0,0]])
        self.x = assign(self.b,self.c,np.array(["step","board","person"]),self.q,self.f,self.m)
        self.ix = np.array([1,2,0])
        self.v = np.array([[1,1,1],[-1,0,1],[1,-1,0]])
        self.a = restore(self.v,self.ix,np.column_stack((self.x,np.zeros(3,int))))

    def test_assigned(self):
        same(self.x[:,:6].T,[self.b,self.c,[-1,-1,1],[-1,-1,1],[1,1,1],[1,1,1]])

    def test_matched_fallback(self):
        same(self.x[:,6:].T,[[0,1,1],[0,-1,1],[0,1,1],[1,1,1]])
        same(self.a[:,-1],self.v)
        same(self.a[1,6:9],np.tile(self.v[1],(3,1)))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            assign(self.b,self.c*0,np.array(["a"]*3),self.q,self.f,self.m)

    def test_disagreement(self):
        parts = dict(partitions(self.x))
        same(parts["axes_agree"],[2])
        same(parts["axes_differ"],[0,1])

    def test_controls(self):
        d = dict(q=self.q,f=self.f,Q=np.array([self.q,[0,1,0]]),Four=np.array([self.f,self.f]))
        stat = shuffle(d,self.a==1,self.a,self.ix)
        self.assertEqual(stat["Q"]["answers_moved"],2)
        self.assertEqual(stat["Four"]["choices_moved"],0)

    def test_counts(self):
        a = self.a[self.ix]
        z = stratum(a==1,self.x,a,np.arange(3))
        self.assertEqual(z["methods"]["Four"]["direct"],2)
        self.assertEqual(z["contrasts"]["Q-B"]["loss"],[1]*3)

    def test_semantics(self):
        r = recount(np.arange(3),self.x,self.a[self.ix],self.q,self.f,self.m,
                    np.array([[1,0],[0,1],[-1,-1]]),np.array([[2,3],[1,1],[0,0]]))
        self.assertEqual(r["fallback"]["conflict"],1)
        self.assertEqual(r["conflicts"],2)

    def test_tally(self):
        z = tally(np.ones((4,2)),np.array([[1,1],[-1,1],[1,-1],[-1,-1]]))
        same([z[k] for k in ("both","camera_wrong_only","body_wrong_only","neither")],[1]*4)
        self.assertEqual(z["predicted_same"],2)
        with self.assertRaises(ValueError):
            tally(np.zeros((4,2)),np.ones((4,2)))
