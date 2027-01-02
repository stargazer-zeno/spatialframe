"""MQ184 analytical moments, split and polarity tests. Use unittest discover -s tests."""
import importlib.util
import itertools
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq184_data import image, local, validate_donor
from mq184_fit import solve


class Inputs(unittest.TestCase):
    def test_image(self):
        x = np.zeros((2,16))
        x[0,13],x[1,15] = -2.,4.
        np.testing.assert_array_equal(image(x),[[-1,0],[0,1]])

    def test_optical(self):
        a = dict(subject=np.array([0]),E=np.eye(3,4)[None,None],x=np.zeros((1,4,3)))
        a["x"][0,:,2] = [10,30,12,19]
        np.testing.assert_array_equal(local(a),[[[-1,1]]])

    def test_split(self):
        validate_donor(np.array([1,2,0,4,5,3]),np.repeat([0,1],3),np.repeat([0,1],3))

    def test_cross_person(self):
        with self.assertRaises(AssertionError):
            validate_donor(np.array([1,2,0]),np.zeros(3,int),np.array([0,1,2]))


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch solver")
class Loss(unittest.TestCase):
    def test_expected(self):
        import torch
        rng = np.random.default_rng(7)
        v = rng.normal(size=(11,4))
        s = rng.integers(-1,2,(11,2)).astype(float)
        r = rng.normal(size=11)
        for a,p in ((1.,0.),(.75,.2),(.45,.1),(0.,0.),(.8,.5)):
            gram = np.eye(8)*.001
            rhs = np.zeros(8)
            prob = {0:1-a,1:a*(1-p),-1:a*p}
            for i,j in itertools.product(prob,repeat=2):
                x = np.hstack([v*s[:,:1]*i,v*s[:,1:]*j])
                w = prob[i]*prob[j]/len(x)
                gram += w*x.T@x
                rhs += w*x.T@r
            expected = np.linalg.solve(gram,rhs)
            actual = solve(torch,*map(torch.as_tensor,(v,s,r)),a,p)
            np.testing.assert_allclose(expected,actual.numpy().ravel(),atol=1e-10)

    def test_fair_coin(self):
        import torch
        v = torch.ones((8,2),dtype=torch.float64)
        self.assertFalse(solve(torch,v,v,v[:,0],1.,.5).any())

    def test_side_swap(self):
        import torch
        v = torch.tensor([[1.,2.],[1.,3.],[1.,4.]],dtype=torch.float64)
        s = torch.tensor([[1.,1.],[1.,-1.],[-1.,1.]],dtype=torch.float64)
        a = solve(torch,v,s,v[:,0],.75,.2)
        b = solve(torch,v,s.flip(1),v[:,0],.75,.2)
        np.testing.assert_allclose(a.numpy(),b.flip(0).numpy(),atol=1e-11)

    def test_illegal_probability(self):
        import torch
        v = torch.ones((4,2))
        with self.assertRaises(ValueError):
            solve(torch,v,v,v[:,0],1.2,.5)
