"""Synthetic masked labels, paired initialization and checkpoint tests for MQ213."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from mq213_data import targets
from mq213_train import pair,losses,advance,restore,read,checkpoint


class Query(unittest.TestCase):
    def test_layout(self):
        q = np.zeros((1,10,3))
        q[:,3,1] = -1
        q[:,5,0] = 1
        q[:,1,2] = 2
        q[:,9,2] = 3
        self.assertEqual(targets(q).tolist(),[[-1,-1,1,-1]])

    def test_isolated(self):
        import torch as t
        a,b,_ = pair(t,"cpu",92)
        x = t.randn(3,16)
        self.assertTrue(t.equal(a(x),b(x)))
        self.assertTrue(all(p.data_ptr()!=q.data_ptr() for p,q in zip(a.parameters(),b.parameters())))
        y = t.randn(3,4)
        def gradients():
            a.zero_grad()
            b.zero_grad()
            sum(losses(a(x),b(x),y)).backward()
            return [t.cat([p.grad.flatten() for p in m.parameters()]) for m in (a,b)]
        m,n = gradients()
        y[:,3] = -y[:,3]
        u,v = gradients()
        self.assertTrue(t.equal(m,u))
        self.assertFalse(t.equal(n,v))

    def test_resume(self):
        import torch as t
        ab = pair(t,"cpu",16)
        x,y,ix = t.randn(4,16),t.randn(4,4),t.arange(4)[None]
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"one.pt"
            checkpoint(t,p,dict(step=1),ab,advance(t,ab,x,y,ix))
            cd = pair(t,"cpu",70)
            restore(t,cd,read(t,p,dict(step=1)))
            self.assertTrue(t.equal(advance(t,ab,x,y,ix),advance(t,cd,x,y,ix)))
            for i in (0,1):
                self.assertTrue(t.equal(ab[i](x),cd[i](x)))

    def test_masking(self):
        import torch as t
        z = t.tensor([[1.,2.]],requires_grad=True)
        a,b = losses(z,z,t.tensor([[1.,0.,0.,0.]]))
        (a+b).backward()
        self.assertEqual(float(b.detach()),0.)
        self.assertLess(z.grad[0,0].item(),0.)
        self.assertEqual(z.grad[0,1].item(),0.)
