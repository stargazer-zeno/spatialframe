"""Synthetic coverage of the MQ180 feature extraction, splitting and solver.

python -B -m unittest discover -s tests -p 'test_mq180.py' -v
"""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq180_data import mispair, prepare, sign
from mq180_fit import local_shift, solve


def toy():
    return np.array([[7,1],[3,1],[6,4],[4,4],[6,6],[4,5],[6,7],[4,9]],float)[None,None]


class Points(unittest.TestCase):
    def test_body(self):
        u = toy()
        x,ok,h,f = prepare(u,np.ones(u.shape[:-1],bool))
        self.assertTrue(ok.all())
        np.testing.assert_allclose(x.reshape(8,2),(u[0,0]-[5,4])/3)
        self.assertEqual((int(h.item()),int(f.item())),(1,1))

    def test_translation_scale(self):
        u = toy()
        v = np.ones(u.shape[:-1],bool)
        np.testing.assert_allclose(prepare(u,v)[0],prepare(20+3*u,v)[0])

    def test_flip(self):
        u = toy()*[-1,1]
        _,_,h,f = prepare(u,np.ones(u.shape[:-1],bool))
        self.assertEqual((h.item(),f.item()),(1,-1))

    def test_degenerate(self):
        u = toy()
        u[:,:,0:2] = u[:,:,2:4]
        x,ok,h,f = prepare(u,np.ones(u.shape[:-1],bool))
        self.assertFalse(ok.any() or h.any() or f.any() or x.any())

    def test_missing(self):
        u = toy()
        v = np.ones(u.shape[:-1],bool)
        v[:,:,7] = False
        self.assertFalse(prepare(u,v)[1].any())

    def test_ties(self):
        np.testing.assert_array_equal(sign(np.array([-2.,-1e-7,1e-7,1.])),[-1,0,0,1])


class Split(unittest.TestCase):
    def test_control(self):
        ok = np.array([True]*6+[False]+[True]*4)
        clip = np.repeat([0,1],[6,5])
        order = mispair(clip,ok)
        np.testing.assert_array_equal(order[[0,5,6,7]],[[0,2,4],[5,1,3],[6,6,6],[7,8,9]])
        ids,local = local_shift(clip,ok,order,0)
        np.testing.assert_array_equal(ids,[7,8,9,10])
        np.testing.assert_array_equal(local[0],[0,1,2])

    def test_held_never_crosses(self):
        ids = np.repeat([0,1],4)
        ok = np.ones(8,bool)
        m = mispair(ids,ok)
        m[0,1] = 5
        with self.assertRaises(ValueError):
            local_shift(ids,ok,m,1)

    def test_real_pair_cannot_be_mistimed(self):
        with self.assertRaises(ValueError):
            mispair(np.zeros(2,int),np.ones(2,bool))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch required for solver")
    def test_solve(self):
        import torch
        rng = np.random.default_rng(8)
        x = rng.normal(size=(15,3,18))
        y = rng.normal(size=(15,3,2))
        y[:,:,1] = y[:,:1,1]
        x[:,:,0] = 1.
        m = mispair(np.zeros(15),np.ones(15,bool))
        p,_ = solve(torch,*map(torch.from_numpy,(x,y,x[:3],m)))
        z = (x-x.mean((0,1)))/np.where(x.std((0,1))==0,1,x.std((0,1)))
        b = y-y.mean((0,1))
        r = z.reshape(-1,18)
        w = np.linalg.solve(r.T@r+.045*np.eye(18),r.T@b.reshape(-1,2))
        np.testing.assert_allclose(p[:,:,1],z[:3]@w+y.mean((0,1)),atol=1e-10)
        np.testing.assert_array_equal(p[:,:,1,0],p[:,:,2,0])
        np.testing.assert_array_equal(p[:,:,2,1],p[:,:,4,1])
        self.assertGreater(float(abs(p[:,:,2,1]-p[:,:,3,1]).max()),1e-6)
