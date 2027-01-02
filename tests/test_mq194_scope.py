"""Check training scope, signed target pairing, intercept and normal equations."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq194_loss import METHODS, REG, arrange, matrix, solve


class Scope(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(52)
        self.x = torch.from_numpy(rng.normal(size=(17,3,5)))
        self.x[:,:,-1] = 1.
        self.y = torch.from_numpy(rng.normal(size=(17,3))*245.+30.)
        self.m = torch.from_numpy(np.stack([rng.permutation(17) for _ in range(3)],1)).long()

    def test_whiten_and_stack(self):
        x,y = self.x,self.y
        for k in METHODS:
            a = matrix(torch,y,k).numpy()
            l = np.linalg.cholesky(a).transpose(0,2,1)
            design = np.vstack([(l@x.numpy()).reshape(-1,5),np.eye(5)[:-1]*np.sqrt(REG*y.numel())])
            b = np.r_[(l@y.numpy()[...,None]).flatten(),np.zeros(4)]
            expected = np.linalg.lstsq(design,b,rcond=None)[0]
            w,d = solve(torch,x,y,k)
            np.testing.assert_allclose(expected,w.numpy(),atol=1e-9,rtol=0.)
            self.assertAlmostEqual(d["objective"],np.sum((design@expected-b)**2)/y.numel())

    def test_same_labels_shift(self):
        x,y = arrange(torch,self.x,self.y,self.m)
        for i in range(3):
            torch.testing.assert_close(x[:,i,:],self.x[self.m[:,i],i,:])
            torch.testing.assert_close(y[:,i],self.y[self.m[:,i],i])
        torch.testing.assert_close(solve(torch,x,y,"C")[0],solve(torch,self.x,self.y,"C")[0])
        self.assertFalse(torch.allclose(solve(torch,x,y,"T")[0],solve(torch,self.x,self.y,"G")[0]))

    def test_repeated_index(self):
        self.m[0,1] = self.m[1,1]
        with self.assertRaises(ValueError):
            arrange(torch,self.x,self.y,self.m)

    def test_joint_intercept(self):
        x = self.x[:,:,-1:]
        b = solve(torch,x,self.y,"C")[0]
        torch.testing.assert_close(b[0],self.y.mean())
        a = matrix(torch,self.y,"G")
        expected = (a@self.y.unsqueeze(-1)).sum()/a.sum()
        self.assertGreater(abs((expected-b[0]).item()),.1)
        torch.testing.assert_close(solve(torch,x,self.y,"G")[0][0],expected)

    def test_solution_scaling(self):
        for k in METHODS:
            t = solve(torch,self.x,self.y,k)[0]
            torch.testing.assert_close(solve(torch,self.x,-2*self.y,k)[0],-2*t)

    def test_no_held_person_target(self):
        from mq194_fit import fold
        from mq180_data import mispair
        ids = np.repeat(np.arange(13),6)
        d = dict(complete=np.ones(len(ids),bool),targets=np.ones((len(ids),3,2)))
        d["shift"] = mispair(ids,d["complete"])
        phi = torch.from_numpy(np.random.default_rng(6).normal(size=(len(ids),3,5)))
        a = fold(torch,phi,ids,d,8)
        d["targets"][ids==8] = np.nan
        b = fold(torch,phi,ids,d,8)
        np.testing.assert_equal(a[1],b[1])
        np.testing.assert_allclose(a[1],1.,atol=1e-10,rtol=0.)
