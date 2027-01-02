"""Synthetic tests for real-pixel occlusion and fixed-index randomness."""
import sys
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq204_mask import masks,distances,covers,pose_crop,variants


class Masks(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[11.5,23.5]]*8)
        self.box = [10,20,14,27]

    def test_pixel_center(self):
        d = distances(self.box,self.p)
        self.assertEqual(d[3,1],0.)
        self.assertEqual(d[0,3],13.)

    def test_segment(self):
        self.p[1] = [17.5,23.5]
        d = distances(self.box,self.p)
        self.assertEqual(d[3,3],0.)
        self.assertEqual(d[3,0],1.)

    def test_tie_order(self):
        n,f,_,_ = masks(self.box,self.p,0,1)
        self.assertEqual(n.tolist(),[13,9,12,14,17])
        self.assertEqual(f[-1],27)

    def test_disjoint(self):
        groups = masks(self.box,self.p,0,1)
        self.assertEqual(groups.shape,(4,5))
        for k in (0,2):
            self.assertEqual(len(np.unique(groups[k:k+2])),10)

    def test_seed(self):
        q = masks(self.box,self.p,2,1)
        np.testing.assert_array_equal(q,masks(self.box,self.p,2,1))
        self.assertFalse(np.array_equal(q[2],masks(self.box,self.p,2,2)[2]))

    def test_padding(self):
        for b in [self.box,[10,20,17,24]]:
            p = Image.new("RGB",(7,7))
            for img in covers(p,b,masks(b,self.p,0,1)):
                y,x = np.where(np.array(img)[:,:,0]==128)
                self.assertEqual(len(y),5)
                u = x if b==self.box else y
                self.assertTrue(((u>=1)&(u<=4)).all())

    def test_wrong_digest(self):
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            pose_crop(Image.new("RGB",(30,30)),self.box,dict(bounds=[self.box],crop_hash=["bad"]),1)

    def test_outside(self):
        self.assertEqual(distances(self.box,np.zeros((8,2)))[0,0],10.5**2+20.5**2)

    def test_no_pixels(self):
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            masks([0,0,1,4],self.p,0,1)

    def test_mask_record(self):
        _,m = variants(Image.new("RGB",(7,7)),self.box,self.p,3,2)
        self.assertEqual((m["person"],m["pixels"],len(m["masks"])),(2,5,4))
