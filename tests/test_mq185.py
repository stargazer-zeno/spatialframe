"""Unit tests for the MQ185 inference path. Run via unittest discover -s tests."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq185_apply import infer, HEADS
from mq185_data import sign, same
from mq181_check import restore


class Plain(unittest.TestCase):
    def test_restore(self):
        y = np.array([[1,0,-1],[0,0,0],[-1,1,0]])
        r = restore(y,np.array([2,0]),np.array([[1,0],[0,-1]]))
        same(r[:,0],[[1,0,-1],[0,0,0],[1,1,1]])
        same(r[:,1],[[ -1,-1,-1],[0,0,0],[-1,1,0]])

    def test_tolerance(self):
        same(sign(np.array([1e-8,1e-7,-1e-7,2e-7,-2e-7])),[0,0,0,1,-1])


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch on compute environment")
class Projection(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2,16))
        self.x[:,13] = -3
        self.x[:,15] = 9
        self.bits = np.array([[1,-1],[0,0]])
        self.mean = np.zeros((2,152))
        self.scale = np.ones_like(self.mean)
        self.w = np.zeros((2,152,5,2))
        self.bias = np.array([[0,6],[4,-3]])
        self.beta = np.zeros((2,5,2,17))
        self.beta[:,:,:,0] = [[3,1],[2,8],[7,13],[99,2],[4,9]]

    def result(self):
        import torch
        p = [self.x,self.bits,self.mean,self.scale,self.w,self.bias,self.beta]
        return infer(torch,*(torch.as_tensor(t,dtype=torch.float64) for t in p)).numpy()

    def test_axes(self):
        same(self.result()[0,0],[0,6,2,-6,1.2,-5,6,6])

    def test_missing(self):
        same(self.result()[1,1],[4,-3,4,4,4,4,4,4])

    def test_one(self):
        self.bits[0,1] = 0
        r = self.result()[0,0]
        same(r[[HEADS.index(k) for k in ("Y","R","Swap")]],[-7,2,8])

    def test_y(self):
        self.mean[:,13] = -400
        self.x[0,15] = 0
        self.assertEqual(self.result()[0,0,HEADS.index("Y")],-7)

    def test_features(self):
        self.mean[1,13],self.scale[1,13] = 1,2
        self.beta[1,0,0,14] = 3
        self.assertEqual(self.result()[1,0,HEADS.index("D")],0)

    def test_isolation(self):
        old = self.result()
        self.bits[0] *= -1
        new = self.result()
        same(old[:,:,:2],new[:,:,:2])
        same(old[:,1],new[:,1])
        same(old[:,:,6],new[:,:,6])
