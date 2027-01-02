"""Synthetic split and regression checks for MQ206.

Run unittest discovery with test_mq206_fit.py. No original samples or labels.
"""
from importlib.util import find_spec
import unittest
import numpy as np
from mq206_fit import fold,solve,RIDGE


class Split(unittest.TestCase):
    def test_all_views(self):
        h = np.repeat(np.arange(13),3)
        complete = np.ones(len(h),bool)
        complete[0] = False
        train = fold(h,complete,4)
        self.assertEqual(list(train),[k for k in range(len(h)) if k and h[k]!=4])

    def test_missing_person(self):
        with self.assertRaises(ValueError):
            fold(np.arange(12),np.ones(12,bool),7)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fold(np.arange(13),np.ones(13,bool),-1)


@unittest.skipUnless(find_spec("torch"),"project torch environment required")
class Regress(unittest.TestCase):
    def setUp(self):
        import torch
        self.t = torch
        self.x = torch.zeros((3,2,152),dtype=torch.float64)
        self.x[:,:,1] = torch.arange(6).reshape(3,2)
        self.y = self.x[:,:,1]*4+7

    def test_scale(self):
        m,s,w,b = solve(self.t,self.x,self.y)
        self.assertEqual(float(m[1]),2.5)
        self.assertAlmostEqual(float(s[1]),np.std(np.arange(6)))
        self.assertEqual(float(b),17.)
        self.assertEqual(float(s[0]),1.)
        self.assertAlmostEqual(float(w[1]),4*float(s[1])/(1+RIDGE))

    def test_view_permutation(self):
        for a,b in zip(solve(self.t,self.x,self.y),solve(self.t,self.x.flip(1),self.y.flip(1))):
            self.t.testing.assert_close(a,b)

    def test_row_normalization(self):
        p = solve(self.t,self.x.repeat(3,1,1),self.y.repeat(3,1))
        for a,b in zip(solve(self.t,self.x,self.y),p):
            self.t.testing.assert_close(a,b)

    def test_constant(self):
        self.assertEqual(int(solve(self.t,self.x,self.y*0+3)[2].count_nonzero()),0)

    def test_dtype(self):
        with self.assertRaises(ValueError):
            solve(self.t,self.x.float(),self.y)
