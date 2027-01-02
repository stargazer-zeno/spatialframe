"""Synthetic agreement, bias and grouping tests. Use unittest discover -s tests."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq183_stats import controls, masks, adjusted, match, overlap, coverage, channel, draws, interval


class Stability(unittest.TestCase):
    def test_partial(self):
        self.assertFalse(match(np.array([[1,0]]),np.array([[1,0]])).item())

    def test_preference(self):
        x = controls(np.arange(6),np.zeros(6),np.ones((6,2,2)))
        self.assertEqual(x["all"]["difference_pp"],0.)
        self.assertEqual(x["swap_opposite"]["n"],0)

    def test_exchange(self):
        t = np.tile([1,-1],(4,2,1))
        t[0,1] *= -1
        x = controls(np.arange(4),np.zeros(4),t)
        self.assertEqual(x["swap_opposite"],dict(n=4,paired=3,control=1,paired_only=3,control_only=1))

    def test_cyclic(self):
        g = np.array([1,2,1,3])
        j,a = masks(g,np.zeros(4))
        np.testing.assert_array_equal(j,[2,3,0,1])
        self.assertFalse(a[0,j[0]])
        self.assertTrue(a[1,j[1]])

    def test_no_support(self):
        x = controls(np.ones(3),np.zeros(3),np.ones((3,2,2)),np.ones((2,3)))
        self.assertEqual(x["all"]["supported_draws"],0)

    def test_equal_receiver(self):
        y = np.array([True,False,True])
        t = np.eye(3,dtype=bool)
        a = np.array([[1,1,1],[1,0,0],[0,0,0]],bool)
        z = adjusted(y,t,a)
        self.assertAlmostEqual(z["difference_pp"],100/3)
        self.assertEqual(z["receivers"],2)

    def test_repeat(self):
        w = draws(np.array([2,2,4]))
        np.testing.assert_array_equal(w[:,0],w[:,1])
        self.assertEqual(interval(w,np.ones(3)),[100.,100.])

    def test_bounds(self):
        b = np.array([[[0,2,0,2],[2,4,0,2]],[[0,2,0,2],[1,3,0,2]]])
        np.testing.assert_array_equal(overlap(b,0,1),[False,True])

    def test_binary(self):
        s = np.array([[1,-1,1,1],[0,0,1,0],[1,0,0,1]])
        a = coverage(s)
        self.assertEqual([a[k] for k in ("both","opposite","left_only","neither","cross_both")],[1]*5)

    def test_missing_first(self):
        z = np.array([[0,0],[0,1],[1,1],[1,-1]])
        v = np.ones_like(z,bool)
        v[0,0] = False
        a = channel(v,z,np.ones_like(z),np.zeros(4,bool))
        self.assertEqual([a[k] for k in ("missing","ties","agree","opposed")],[1]*4)
