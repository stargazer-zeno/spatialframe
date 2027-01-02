"""Synthetic checks of MQ181. Run unittest discover -s tests -p test_mq181.py."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq181_data import ankles
from mq181_apply import project
from mq181_check import actions, reconstruct, restore, METHODS


class Transfer(unittest.TestCase):
    def setUp(self):
        self.d = dict(main=np.arange(2),face=np.array([-1,1]),height=np.array([1,-1]),
                      pol=np.array([-1,1]),h=np.array([-1,1]),geo=np.zeros((2,7),int),
                      ok=np.ones(2,bool))
        self.raw = np.ones((13,2,5,2))

    def test_anatomy(self):
        t = actions(self.d,self.raw)
        np.testing.assert_array_equal(t[:,METHODS.index("B")],[-1,1])
        np.testing.assert_array_equal(t[:,METHODS.index("Double")],[1,1])
        np.testing.assert_array_equal(t[:,METHODS.index("FaceC")],[1,1])

    def test_mean_not_majority(self):
        self.raw[0] = -14
        np.testing.assert_array_equal(actions(self.d,self.raw)[:,2],[1,-1])

    def test_zero_margin(self):
        self.raw[0] = -12
        self.assertFalse(actions(self.d,self.raw)[:,:8].any())

    def test_mismatched_head(self):
        self.raw[0,0,4,1] = .9
        with self.assertRaises(AssertionError):
            actions(self.d,self.raw)

    def test_unavailable(self):
        self.d["ok"][1] = False
        self.assertFalse(actions(self.d,self.raw)[1].any())

    def test_full_fallback(self):
        v = np.array([[1,-1,0],[0,1,1],[-1,-1,-1]])
        a = restore(v,np.array([2,0]),np.array([[1,0],[-1,0]]))
        np.testing.assert_array_equal(a[:,1],v)
        np.testing.assert_array_equal(a[:,0],[[-1]*3,[0,1,1],[1]*3])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            restore(np.ones((2,3)),np.array([0,0]),np.ones((2,2)))

    def test_reflected_depth(self):
        z = np.tile(np.arange(1.,11.),(10,1))
        pts = np.array([[8,6],[2,6]])
        torso = np.array([[7,1,1],[2,1,1],[6,4,1],[4,4,1]])
        a = ankles(np.stack([z,z[:,::-1]]),[10,10],pts,torso)
        np.testing.assert_array_equal(a[:,0],[1,1])
        np.testing.assert_array_equal(a[0],a[1])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"GPU environment supplies torch")
    def test_columns(self):
        import torch
        rng = np.random.default_rng(20270102)
        x,m,s,w,b = [rng.normal(size=t) for t in ((3,16),(2,152),(2,152),(2,152,5,2),(2,2))]
        q = [m,abs(s)+1,w,b]
        a = project(torch,*map(torch.as_tensor,[x,*q]))
        np.testing.assert_allclose(a.numpy(),reconstruct(x,q),atol=1e-12)
