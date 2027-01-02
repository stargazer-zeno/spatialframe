"""Tests for MQ198 fold isolation and pose-to-vote boundaries."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq198_lock import cpu, decisions, selected, prepare, same


class Frozen(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((4,6,16))
        self.m = np.zeros((13,3,152))
        self.w = np.zeros_like(self.m)
        self.b = np.arange(39).reshape(13,3)
        self.p = (self.m,self.m+1,self.w,self.b)
        self.h = np.array([4,4,9,9,12,12])

    def test_fold(self):
        same(cpu(self.x,self.h,self.p),np.tile(self.b[self.h],(4,1,1)))
        self.h[-1] = -1
        with self.assertRaises(ValueError):
            cpu(self.x,self.h,self.p)

    def test_cross_term(self):
        self.x[:,:,0] = 3
        self.x[:,:,1] = 2
        self.w[:,1,17] = 1
        same(cpu(self.x,self.h,self.p)[0]-self.b[self.h],np.tile([0,6,0],(6,1)))

    def test_invalid(self):
        z = cpu(self.x,self.h,self.p)
        ok = np.ones((4,6),bool)
        ok[1] = False
        z[0,1] = [1e-8,-1e-7,2e-7]
        v = decisions(z,ok)
        same(v[1],0)
        same(v[0,1],[0,0,1])
        same(v[2:],1)

    def test_rejection(self):
        r = dict(choices={"first":[None,"no_person"]})
        xy,ok = selected([r],"first")
        same(prepare(xy,ok)[1],False)
        same(xy,0)

    def test_frame_bounds(self):
        j = np.ones((1,133,3))
        j[0,5:7,1] = 2
        j[0,16,2] = .5
        r = dict(choices={"frame":[0,"frame"]},joints=j)
        xy,ok = selected([r],"frame")
        same(prepare(xy,ok)[1],True)
        j[0,15,0] = 3840
        xy,ok = selected([r],"frame")
        same(prepare(xy,ok)[1],False)
