"""Unit tests for the MQ208 fixed camera predictor.

Run unittest discovery with test_mq208_lock.py before inference. Synthetic poses only.
"""
from importlib.util import find_spec
import unittest
import numpy as np
from mq180_check import columns
from mq208_lock import automatic,predict,apply


class Votes(unittest.TestCase):
    def test_mask(self):
        valid = np.array([[True,False],[False,True]])
        raw = np.ones((5,2,2,2))
        raw[2] = -1
        raw[4] = 1e-7
        out = automatic(raw,valid)
        np.testing.assert_array_equal(out[2,1],-valid.astype(int))
        np.testing.assert_array_equal(out[4],0)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            automatic(np.full((5,2,2,2),np.inf),np.zeros((2,2),bool))

    def test_both_models(self):
        w = np.zeros((13,2,153,5))
        w[:,:,-1,0] = np.arange(13)[:,None]
        w[:,0,0,1] = 2.
        w[:,1,0,1] = -3.
        x = np.ones((2,3,16))
        x[1] *= 4
        v = predict(w,x,np.array([7,1,9]))
        np.testing.assert_array_equal(v[0,1,0],[7,1,9])
        np.testing.assert_array_equal(v[1,1,1],-12.)
        np.testing.assert_array_equal(v[1,0,0],2.)

    @unittest.skipUnless(find_spec("torch"),"torch environment required")
    def test_projection(self):
        import torch
        rng = np.random.default_rng(77)
        w = rng.normal(size=(13,2,153,5))
        x = rng.normal(size=(2,9,16))
        h = rng.integers(13,size=9)
        raw = apply(torch,torch.tensor(columns(x)),w,torch.tensor(h))
        np.testing.assert_allclose(raw.numpy(),predict(w,x,h),atol=1e-10,rtol=0)
