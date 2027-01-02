"""Validate the synchronized loss on small synthetic views before real fitting."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from mq180_fit import local_shift
from mq180_data import mispair
from mq193_loss import REG, TOL, basis, standardized, design, pair, loss, solve


class ViewTraining(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.randn((8,3,5),generator=torch.Generator().manual_seed(923),dtype=torch.float64)
        self.x[:,:,-1] = 1.
        self.theta = torch.linspace(-1.,2.,5,dtype=torch.float64)
        self.y = torch.tensor([[1,1,-1],[-1,1,1]]*4,dtype=torch.float64)
        order = torch.tensor(mispair(np.repeat([0,1],4),np.ones(8,bool)))
        self.a,self.b = pair(torch,self.x,self.y,order)

    def close(self,a,b):
        torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-11)

    def test_autograd_gradient_hessian(self):
        for joint in (True,False):
            for a in (self.a,self.b):
                def formula(t):
                    e = torch.exp(-torch.einsum("nvp,p->nv",a,t))
                    f = torch.log1p(e.mean(1)) if joint else torch.log1p(e)
                    return f.mean()+REG*t[:-1].square().sum()
                t = self.theta.clone().requires_grad_()
                f,g,h = loss(torch,a,self.theta,joint)
                self.close(formula(t),f)
                self.close(torch.autograd.grad(formula(t),t)[0],g)
                self.close(torch.autograd.functional.hessian(formula,t),h)
                self.assertGreater(float(torch.linalg.eigvalsh(h).min()),0.)

    def test_constant_margins(self):
        for x in (self.a[:,:1].expand(-1,3,-1),self.a*0):
            for u,v in zip(loss(torch,x,self.theta,True)[:2],loss(torch,x,self.theta,False)[:2]):
                self.close(u,v)

    def test_jensen_gap_positive(self):
        a,b = [loss(torch,self.a,self.theta,j,False) for j in (False,True)]
        self.assertGreater(b,a)
        m = torch.log1p(torch.exp(-(self.a@self.theta)))
        self.assertAlmostEqual(float(b-a),float((torch.logsumexp(m,1)-np.log(3)-m.mean(1)).mean()))

    def test_zero_start_and_unpenalized_bias(self):
        t = self.theta*0
        for j in (True,False):
            self.assertAlmostEqual(float(loss(torch,self.a,t,j,False)),np.log(2))
        t[-1] = 7.
        self.assertAlmostEqual(float(loss(torch,self.x,t,True,False)),np.log1p(np.exp(-7)))

    def test_extreme(self):
        for j in (True,False):
            for u in loss(torch,self.b,self.theta*1e5,j):
                self.assertTrue(torch.isfinite(u).all())

    def test_mispair_keeps_independent_loss(self):
        for u,v in zip(loss(torch,self.a,self.theta,False),loss(torch,self.b,self.theta,False)):
            self.close(u,v)
        self.assertGreater(abs(float(loss(torch,self.a,self.theta,True,False)-
                                      loss(torch,self.b,self.theta,True,False))),1e-5)

    def test_swap_all_cameras(self):
        for u,v in zip(loss(torch,self.a,self.theta,True),loss(torch,self.a[:,[2,0,1]],self.theta,True)):
            self.close(u,v)

    def test_invert_labels(self):
        for j in (True,False):
            t,h = solve(torch,self.a,j)
            b,q = solve(torch,-self.a,j)
            self.close(t,-b)
            self.assertLessEqual(h[-1]["grad_inf"],TOL)
            self.assertLessEqual(q[-1]["grad_inf"],TOL)

    def test_opposite_answers(self):
        a = torch.stack([self.y,torch.ones_like(self.y)],2)
        t,_ = solve(torch,a*self.y[...,None],True)
        self.close((a@t).sign(),self.y)

    def test_invalid_targets(self):
        with self.assertRaises(ValueError):
            pair(torch,self.x,self.y*0,torch.zeros_like(self.y,dtype=torch.long))

    def test_training_shift_cannot_enter_test_person(self):
        ids = np.repeat(np.arange(2),4)
        valid = np.ones(8,bool)
        sh = mispair(ids,valid)
        x,b = local_shift(ids,valid,sh,0)
        np.testing.assert_array_equal(x,[4,5,6,7])
        np.testing.assert_array_equal(b,sh[4:]-4)
        sh[4,1] = 0
        with self.assertRaises(ValueError):
            local_shift(ids,valid,sh,0)

    def test_basis_and_standardization(self):
        x = torch.cat((self.x,torch.ones((8,3,11),dtype=torch.float64)),-1)
        v = basis(torch,x)
        mean,sd = standardized(torch,v[1:])
        z = design(torch,v[:1],mean,sd)
        self.assertEqual(z.shape,(1,3,153))
        self.close(z[:,:,-1],torch.ones_like(z[:,:,-1]))
        self.close(z[:,:,-2],torch.zeros_like(z[:,:,-2]))
        self.close(v[:,:,16],x[:,:,0]**2)
