"""Synthetic geometry and training isolation tests for MQ207.

Run unittest discovery with test_mq207_fit.py. No dataset or GPU required.
"""
from importlib.util import find_spec
import unittest
import numpy as np
from mq207_fit import keys,solve,VIEWS
from mq207_geometry import rotate,observe,analytic,moments,permutation,fallback,STEP


class Isolation(unittest.TestCase):
    def test_keys(self):
        for h in range(13):
            for p in VIEWS:
                a = keys(h,p)
                self.assertEqual(len(set(a)),24)
                self.assertTrue(all(i!=h and c in p for i,c in a))

    def test_bad_fold(self):
        for h,p in [(13,VIEWS[0]),(1,(1,2,0)),(-1,VIEWS[1])]:
            with self.assertRaises(ValueError):
                keys(h,p)

    def test_shift(self):
        out = permutation(np.array([1,1,2,1,2]),np.array([3,2,0,1,4]))
        self.assertEqual(list(out),[3,0,4,1,2])

    def test_unique(self):
        with self.assertRaises(ValueError):
            permutation(np.array([0,0]),np.array([1,1]))


@unittest.skipUnless(find_spec("torch"),"project torch environment required")
class Geometry(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        self.q = torch.tensor([[[-2,-4,11],[2,-3,9],[-1,0,9],[2,1,12],
                                [-1,3,9],[1,3,11],[-2,6,11],[3,5,10]]],dtype=torch.float64)
        self.k = torch.diag(torch.tensor([80.,100.,1.],dtype=torch.float64))

    def test_quarter(self):
        p = rotate(self.t,self.q,np.pi/2)
        self.assertAlmostEqual(float(p[0,6,2]-p[0,7,2]),5.)
        self.t.testing.assert_close(p[:,2:4].mean(1),self.q[:,2:4].mean(1))

    def test_translation(self):
        shift = self.t.tensor([3.,5.,9.])
        self.t.testing.assert_close(rotate(self.t,self.q+shift,.4),rotate(self.t,self.q,.4)+shift)

    def test_product(self):
        def z(angle):
            return observe(self.t,rotate(self.t,self.q,angle),self.k)[0]
        diff = (z(STEP)-z(-STEP))/(2*STEP)
        self.t.testing.assert_close(diff,analytic(self.t,self.q,self.k),atol=1e-7,rtol=1e-6)
        self.assertEqual(float(diff[0,-1]),0.)

    def test_invalid_fallback(self):
        base = observe(self.t,self.q,self.k)
        bad = observe(self.t,-self.q,self.k)
        z,y,n = fallback(self.t,base,bad)
        self.t.testing.assert_close(z,base[0])
        self.t.testing.assert_close(y,base[1])
        self.assertEqual(n,1)

    def test_degenerate(self):
        self.q[:,:2] = self.q[:,2:4]
        self.assertFalse(bool(observe(self.t,self.q,self.k)[2][0]))

    def test_constant_fit(self):
        part,_,_ = moments(self.t,self.q,self.k,[0])
        self.assertEqual(float(part[2][-1].abs().sum()),0.)
        self.assertEqual(float(part[3][-1]),0.)
        a = solve(self.t,[part])
        z = observe(self.t,self.q,self.k)[0]
        self.t.testing.assert_close((z@a)[0,:4],self.t.ones(4,dtype=a.dtype))
        self.t.testing.assert_close(a[:,1],a[:,3])
