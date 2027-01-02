"""Synthetic MQ182 geometry controls. Run unittest discover -s tests -p test_mq182.py."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq182_data import offset
from mq182_worlds import enumerate_views
from mq182_check import reference


def example():
    x = np.array([[0.,0.,10.],[1.,0.,9.],[0,2,10],[0,1,10],
                  [2,2,10],[-2,2,10],[0,-1,7],[2,-1,10]])
    return x[None,None],np.eye(3)[None,None]


class Geometry(unittest.TestCase):
    def test_circular(self):
        c = np.repeat([1,2],[4,6])
        np.testing.assert_array_equal(offset(c),[1,2,3,0,6,7,8,9,4,5])

    def test_short(self):
        with self.assertRaises(ValueError):
            offset(np.array([1,1]))

    def test_disjoint(self):
        with self.assertRaises(ValueError):
            offset(np.array([1,2,1]))

    def test_original_and_alternative(self):
        a,err = reference(*example())
        self.assertAlmostEqual(a["roots"][0,0,1,0],4.)
        np.testing.assert_allclose(a["margins"][0,0,:2],[[1,1],[-5,-5]])
        self.assertLess(err["pixel"],1e-9)

    def test_tangent(self):
        x,k = example()
        x[0,0,6,2] = 10
        a,err = reference(x,k)
        self.assertEqual(err["repeat"],1)
        np.testing.assert_array_equal(a["valid"].ravel(),[True,False,True,False])

    def test_nonpositive(self):
        x,k = example()
        x[0,0,6,2] = 4
        a,err = reference(x,k)
        self.assertEqual(err["rejected"],1)
        self.assertFalse(a["valid"][0,0,1])

    def test_axis(self):
        x,k = example()
        x[0,0,4] = x[0,0,5]
        with self.assertRaises(ValueError):
            reference(x,k)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch environment only")
    def test_reflection_equals_product(self):
        import torch
        x,k = example()
        for z in [4.,7.,10.]:
            x[0,0,6,2] = z
            obs = enumerate_views(torch,torch.as_tensor(x))
            for name,arr in reference(x,k)[0].items():
                np.testing.assert_allclose(obs[name].numpy(),arr,atol=1e-10)
