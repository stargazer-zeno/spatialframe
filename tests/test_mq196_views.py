"""Synthetic tests of prompt isolation and semantic order alignment."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq196_views import clean, prompts, decoded, permute
from numpy.testing import assert_array_equal as same


class Menus(unittest.TestCase):
    def test_strip(self):
        self.assertEqual(clean("Which foot is ahead?\nA. Left\nB. Right"),"Which foot is ahead?")
        self.assertEqual(clean("Which leg is on the left? Answer: Right"),"Which leg is on the [side]?")

    def test_block(self):
        for x in ("Which hand?", "Which leg <|eot|>?", "Which leg A. one B. two"):
            with self.assertRaises(ValueError):
                clean(x)

    def test_reverse(self):
        a,b = [m.splitlines() for m in prompts("Which foot leads?",4)]
        self.assertEqual(a[-1],b[-1])
        self.assertEqual([i[2:] for i in a[1:-1]],[i[2:] for i in reversed(b[1:-1])])

    def test_cancellation(self):
        a = np.array([[[2.,7.],[1.,8.]]])
        q,f,m,_,_ = decoded(a,np.zeros((1,2,4)))
        same(q,[0])
        same(m,[[5,-7]])
        same(f,[-1])

    def test_order(self):
        a = np.array([[[1,2],[2,1]],[[3,2],[1,3]]])
        b = np.array([[[0,3,1,2],[2,1,3,0]],[[1,2,3,4],[4,3,2,1]]])
        q,f,_,o,v = decoded(a,b)
        same(q,[1,0])
        same(f,[1,-1])
        same(o,[[1,1],[0,0]])
        same(v,[[1,1],[3,3]])

    def test_ties(self):
        q,f,_,a,b = decoded(np.zeros((1,2,2)),np.zeros((1,2,4)))
        same(q,0)
        same(f,-1)
        same(a,-1)
        same(b,-1)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            decoded(np.ones((1,2,2)),np.full((1,2,4),np.nan))
