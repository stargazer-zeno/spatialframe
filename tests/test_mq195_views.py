"""Check continuous pooling, anatomical direction and single-view projection."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq195_views import switches, votes, bounds, same
import torch
from mq195_views import project


class Votes(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = np.ones((13,2,6))
        self.ok = np.ones(2,bool)
        self.pol = np.array([1,-1])

    def test_continuous_before_sign(self):
        self.x[-1,:,1] = -20.
        z = votes(self.x,self.ok,self.pol)
        same(z[:,:2],[[1,-1],[-1,1]])

    def test_invalid_is_zero(self):
        self.ok[0] = False
        z = votes(self.x,self.ok,self.pol)
        same(z[0],0)
        same(z[1],-1)

    def test_threshold(self):
        self.x[:,:,2:4] = [1.e-8,-2.e-7]
        same(votes(self.x,self.ok,self.pol)[:,2:4],[[0,-1],[0,1]])

    def test_missing_polarity(self):
        with self.assertRaises(ValueError):
            votes(self.x,self.ok,self.pol*0)

    def test_poison(self):
        self.x[4,1,2] = np.nan
        with self.assertRaises(ValueError):
            votes(self.x,self.ok,self.pol)

    def test_design_intercept(self):
        a = torch.zeros((13,153,6),dtype=torch.float64)
        a[:,-1] = torch.arange(13)[:,None]
        a[:,16] = 3.
        x = a.new_full((5,16),2.)
        m = a.new_full((13,152),1.)
        z = project(torch,x,m,m*3,a)
        torch.testing.assert_close(z,a[:,-1:, :].expand_as(z)+3.)

    def test_single_and_batch(self):
        rng = np.random.default_rng(3)
        x,w,m = [torch.from_numpy(rng.normal(size=k)) for k in ((4,16),(13,153,6),(13,152))]
        p = (m,abs(m)+1.,w)
        z = project(torch,x,*p)
        torch.testing.assert_close(z,torch.cat([project(torch,r[None],*p) for r in x],dim=1))
