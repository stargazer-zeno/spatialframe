"""Synthetic tests of MQ178's fixed actor, prompt, palette and routed costs.

python -B -m unittest discover -s tests -p 'test_mq178.py' -v
No HICO files, labels or GPUs required.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq178_views import render
from mq178_capture import controls
from mq178_roster import fees

ITEM = dict(image="mock.jpg",name="tennis_racket",person=[8,9,110,108],points=[[21,30],[90,62]],
            sha="abc",size=[128,128])


def photo(_):
    return Image.new("RGB",(128,128))


class Pairs(unittest.TestCase):
    @patch("mq58_capture.photo", photo)
    def test_ring_swaps(self):
        a,qs,st = render(ITEM)
        self.assertIn("holding the tennis racket?",qs["L"])
        self.assertEqual(qs["R"].replace("red ring","blue ring"),qs["B"])
        self.assertEqual(len(set(st["rgb"])),2)
        for im in a:
            self.assertEqual(im.getpixel((8,9)),(192,192,192))

    def test_order(self):
        with self.assertRaises(ValueError):
            render(dict(ITEM,points=[[20,6],[5,7]]))

    def test_fields(self):
        with self.assertRaises(ValueError):
            render(dict(ITEM,truth=-1))

    def test_points(self):
        with self.assertRaises(ValueError):
            render(dict(ITEM,points=[[1,1],[128,1]]))

    @patch("mq58_capture.photo", photo)
    def test_prompt_order(self):
        seen = []
        def measure(*args):
            seen.append(args[-1])
            return dict(grid=[[1,1,1]]*2,scores=[[0.]*14]*2,seconds=.1)
        _,qs,st = render(ITEM)
        with patch("mq178_capture.measure",measure):
            result,cost = controls(None,None,None,None,ITEM,st,1,False)
        self.assertEqual(seen,[qs[k] for k in "RBL"])
        self.assertAlmostEqual(cost,.3)
        self.assertFalse(result["shared"])

    @patch("mq58_capture.photo", photo)
    def test_bad_fingerprint(self):
        with self.assertRaises(ValueError):
            controls(None,None,None,None,ITEM,{},1,False)


class Routes(unittest.TestCase):
    def test_active_and_fallback(self):
        actual = fees(np.array([3,3,1,-1,0,2]),np.array([1,0,0,0,0,0],bool),
                      np.arange(2,8),[18,19],[22,23])
        np.testing.assert_array_equal(actual,[[18,2,22,0,18],[19,3,23,19,19],
                                              [0,4,0,0,0],[0,5,0,0,0],
                                              [6,6,6,6,6],[7,7,7,7,7]])

    def test_unsupported_geometry(self):
        with self.assertRaises(ValueError):
            fees(np.array([1]),np.array([True]),np.array([2]),[],[])
