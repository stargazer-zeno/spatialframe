"""Synthetic MQ183 medians and reflections. Use unittest discover -s tests."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq183_data import boxes, extract
from mq183_measure import medians, compare
from mq183_check import reference


class Windows(unittest.TestCase):
    def setUp(self):
        z = np.arange(1,101,dtype=np.float32).reshape(10,10)
        self.z = np.stack([z,z[:,::-1]])
        self.xy = np.array([[0.,0.],[2.5,1.],[9.9,9.8],[8.,7.]])

    def test_corners(self):
        b = boxes(self.xy,[10,10])
        np.testing.assert_array_equal(b[0,:3],[[0,2,0,2],[0,3,1,4],[8,10,8,10]])

    def test_mirror(self):
        a,b = reference(self.z,self.xy)
        np.testing.assert_array_equal(a["depth"][:,0],a["depth"][:,1])
        vals = [np.median(row) for row in extract(self.z,b)]
        np.testing.assert_array_equal(vals,a["depth"].ravel())

    def test_inset(self):
        a = boxes(self.xy,[10,10])
        np.testing.assert_array_equal(a[3,0],[1,4,1,4])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            boxes(self.xy,[9,10])

    def test_even(self):
        a,_ = reference(self.z,self.xy)
        self.assertEqual(a["depth"][0,0,0],6.5)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch environment only")
    def test_medians(self):
        import torch
        p = torch.tensor([[1.,4.,3.,2.],[3.,1.,4.,-5.],[2.,float("nan"),7.,4.]])
        a = medians(torch,p,torch.tensor([4,3,3]))
        np.testing.assert_array_equal(a.numpy(),[2.5,3.,np.nan])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch environment only")
    def test_polarity(self):
        import torch
        x = torch.tensor([[[[3.,4.,5.,2.],[3.,4.,5.,2.]]]])
        a = compare(torch,x.double())
        np.testing.assert_array_equal(a["stable"].numpy().ravel(),[1,-1,1,-1])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch environment only")
    def test_missing(self):
        import torch
        x = torch.tensor([[[[3.,4.,0.,4.],[3.,4.,5.,2.]]]])
        a = compare(torch,x.double())
        np.testing.assert_array_equal(a["stable"].numpy().ravel(),[0,0,0,-1])
        np.testing.assert_array_equal(a["valid"][0,0,0].numpy(),[False,True,False,True])
