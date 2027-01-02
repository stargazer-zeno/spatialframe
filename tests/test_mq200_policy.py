"""Synthetic crop, score contrast, fallback and upper-body tests for MQ200."""
from pathlib import Path
import unittest
import sys
from PIL import Image
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq200_policy import arm, choose, crop, policy


class Policy(unittest.TestCase):
    def setUp(self):
        self.im = Image.new("RGB",(15,12),(2,3,4))
        self.pts = np.ones((133,3))
        self.pts[5:13,:2] = [[4,3],[7,3],[4,4],[7,4],[4,5],[7,5],[4,8],[7,8]]

    def test_pad(self):
        p,b = crop(self.im,[1.8,1.2,3.5,6.9])
        self.assertEqual(b,[1,1,4,7])
        self.assertEqual(p.size,(6,6))
        self.assertEqual([p.getpixel((x,1))[0] for x in range(6)],[128,2,2,2,128,128])

    def test_outside(self):
        with self.assertRaises(ValueError):
            crop(self.im,[-1,1,2,3])

    def test_contrast(self):
        orig = {"largest":[3,"x"],"central":[2,"x"],"first":[1,"x"]}
        z = np.array([[9,8,4],[7,1,5],[6,5,8]],float)
        v = policy(orig,[None,1,1],z)
        self.assertEqual([v[k][0] for k in ("contrast","motion","person","arms")],[2,1,3,3])
        np.testing.assert_array_equal(policy(orig,[None,1,1],z+10)["contrast"],v["contrast"])

    def test_tie(self):
        self.assertEqual(choose([3,2,3],2),[2,"tie"])
        self.assertEqual(choose([3,2,None],2),[2,"incomplete"])
        self.assertEqual(choose([-1],1),[1,"unique"])

    def test_nan(self):
        with self.assertRaises(ValueError):
            choose([1,float("nan")],1)

    def test_both_arms(self):
        self.assertEqual(arm(self.pts,self.im.size),0)
        self.pts[[7,9],1] = [2,1]
        self.assertEqual(arm(self.pts,self.im.size),1)
        self.pts[[8,10],1] = [2,1]
        self.assertEqual(arm(self.pts,self.im.size),2)

    def test_mask(self):
        self.pts[5:13,2] = .5
        self.pts[13:,2] = .2
        self.assertEqual(arm(self.pts,self.im.size),0)
        self.pts[6,2] = .49
        self.assertIsNone(arm(self.pts,self.im.size))

    def test_degenerate(self):
        self.pts[9] = self.pts[7]
        self.assertIsNone(arm(self.pts,self.im.size))


if __name__=="__main__":
    unittest.main()
