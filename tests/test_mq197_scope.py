"""Check frame conventions, timing and held-out identity boundaries."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq180_data import mispair, same
from mq180_fit import local_shift
from mq197_data import camera


class Frames(unittest.TestCase):
    def setUp(self):
        self.e = np.tile(np.eye(3,4),(2,3,1,1))
        self.e[1,1,:,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
        self.e[:,:,:,3] = np.arange(18).reshape(2,3,3)*12.5
        self.x = np.array([[[1.,2.,3.],[5.,-2.,10.]]])
        self.ids = np.ones(1,int)

    def test_right_near(self):
        y,a,_ = camera(self.x,self.e,self.ids)
        same(-y[0,:,2],[-7,4,-7])
        same(y[0,1]@a[1,1],[4,-4,7])

    def test_translation(self):
        y,_,_ = camera(self.x,self.e,self.ids)
        self.e[:,:,:,3] += 999
        same(camera(self.x+126,self.e,self.ids)[0],y)

    def test_reflection(self):
        self.e[1,0,2,2] = -1
        with self.assertRaises(ValueError):
            camera(self.x,self.e,self.ids)

    def test_imprecise_inverse(self):
        self.e[1,1,0,2] += 1e-6
        y,a,r = camera(self.x,self.e,self.ids)
        self.assertLess(r["recovery_mm"],1e-10)
        self.assertGreater(r["orth"],0)
        np.testing.assert_allclose(y[0,1]@a[1,1],[4,-4,7],rtol=0,atol=1e-10)

    def test_split(self):
        clip = np.repeat(np.arange(6),5)
        ok = np.ones(len(clip),bool)
        ids = clip//2
        shift = mispair(clip,ok)
        tr,m = local_shift(ids,ok,shift,1)
        same(clip[tr[m]],np.repeat(clip[tr,None],3,1))
        self.assertFalse((ids[tr]==1).any())
        shift[0,1] = 10
        with self.assertRaises(ValueError):
            local_shift(ids,ok,shift,1)
