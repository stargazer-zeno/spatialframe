"""Synthetic loss isolation, paired initialization and checkpoint tests for MQ212."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from mq212_data import targets
from mq212_train import pair,losses,advance,restore,read,checkpoint


class Query(unittest.TestCase):
    def test_layout(self):
        q = np.zeros((1,10,3))
        q[:,3,1] = -1
        q[:,5,0] = 1
        q[:,1,2] = 2
        q[:,9,2] = 3
        self.assertEqual(targets(q).tolist(),[[2,-2,-3,3]])

    def test_isolated(self):
        import torch as t
        a,b,_ = pair(t,"cpu",92)
        x = t.randn(3,16)
        self.assertTrue(t.equal(a(x),b(x)))
        self.assertTrue(all(p.data_ptr()!=q.data_ptr() for p,q in zip(a.parameters(),b.parameters())))
        y = t.randn(3,34)
        def gradients():
            a.zero_grad()
            b.zero_grad()
            sum(losses(a(x),b(x),y)).backward()
            return [t.cat([p.grad.flatten() for p in m.parameters()]) for m in (a,b)]
        m,n = gradients()
        y[:,33] += 100
        u,v = gradients()
        self.assertTrue(t.equal(m,u))
        self.assertFalse(t.equal(n,v))

    def test_resume(self):
        import torch as t
        ab = pair(t,"cpu",16)
        x,y,ix = t.randn(4,16),t.randn(4,34),t.arange(4)[None]
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"one.pt"
            checkpoint(t,p,dict(step=1),ab,advance(t,ab,x,y,ix))
            cd = pair(t,"cpu",70)
            restore(t,cd,read(t,p,dict(step=1)))
            self.assertTrue(t.equal(advance(t,ab,x,y,ix),advance(t,cd,x,y,ix)))
            for i in (0,1):
                self.assertTrue(t.equal(ab[i](x),cd[i](x)))

    def test_scaling(self):
        import torch as t
        y = t.ones(2,34)
        z = y*0
        self.assertEqual([float(v) for v in losses(z,z,y)],[1]*4)
