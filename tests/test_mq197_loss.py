"""Check MQ197's factored normal equations against direct vector losses."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq197_loss import fitted, gram, METHODS, REG


class Solve(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(119)
        f = lambda *s: torch.randn(*s,generator=rng,dtype=torch.float64)
        self.x = f(11,3,5)
        self.x[:,:,-1] = 1
        self.y = f(11,3,3)
        self.a = torch.linalg.qr(f(2,3,3,3))[0]
        self.counts = (6,5)
        self.r = self.a[torch.tensor([0]*6+[1]*5)]
        v = torch.arange(3)
        self.shift = torch.cat([(torch.arange(n)[:,None]+v)%n+start for n,start in ((6,0),(5,6))])

    def run_models(self):
        return fitted(torch,self.x,self.y,self.a,self.counts,self.shift)

    def test_gradient_and_value(self):
        w,rec = self.run_models()
        for j,k in enumerate(METHODS):
            theta = w[:,j].clone().requires_grad_()
            p = self.x@theta
            cost = (p-self.y).square().sum(-1).mean()+REG*theta[:-1].square().sum()
            z = torch.einsum("tvc,tvci->tvi",p,self.r)
            if k=="T":
                z = z[self.shift,torch.arange(3)]
            if k in ("T","V"):
                cost = cost+(z-z.mean(1,keepdim=True)).square().sum(-1).mean()
            if k=="D":
                cost = cost+2/3*z.square().sum(-1).mean()
            cost.backward()
            self.assertAlmostEqual(rec[k]["objective"],cost.item(),places=11)
            self.assertLess(theta.grad.abs().max().item(),1e-11)

    def test_axis(self):
        w,_ = self.run_models()
        x = self.x.flatten(0,1)
        ref = torch.linalg.solve(x.T@x+33*REG*torch.diag(torch.tensor([1.,1.,1.,1.,0.],
                   dtype=x.dtype)),x.T@self.y[:,:,2].flatten())
        torch.testing.assert_close(w[:,0,2],ref,atol=1e-12,rtol=1e-12)

    def test_diagonal(self):
        g = gram(torch,self.x,self.a,self.counts,True)
        x = self.x.flatten(0,1)
        torch.testing.assert_close(g,torch.kron(x.T@x,torch.eye(3,dtype=x.dtype))*2/3)

    def test_free_constant(self):
        self.a[:] = torch.eye(3)
        self.y[:] = torch.tensor([3.,4.,5.])
        w,_ = self.run_models()
        torch.testing.assert_close(w[-1,1],self.y[0,0])
        torch.testing.assert_close(w[-1,2],self.y[0,0]*.6)

    def test_world_basis(self):
        ref = self.run_models()[0]
        self.a = self.a.flip(-1)
        torch.testing.assert_close(self.run_models()[0],ref)

    def test_wrong_size(self):
        self.counts = (3,7)
        with self.assertRaises(ValueError):
            self.run_models()

    def test_wrong_order(self):
        self.shift[0,1] = self.shift[1,1]
        with self.assertRaises(ValueError):
            self.run_models()
