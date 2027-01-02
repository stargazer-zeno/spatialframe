"""Synthetic single-axis and quadratic checks. Run unittest discovery on this file."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq202_axes import choose,grid,quadratic,cpu


class Axes(unittest.TestCase):
    def example(self,change=None):
        a = [np.asarray(t) for t in ([0,0,0,0,1],[0,0,1,3,3],[1,2,1,5,1],
             [.4,.4,.4,.3,0.],[3,2,1,1,1],[-1,-1,-1,0,0],[1,-1,0])]
        if change:
            a[change[0]][change[1]] = change[2]
        return choose(*a)

    def test_ties(self):
        r = self.example()
        np.testing.assert_array_equal(r["selected"],[[0,1],[-1,-1],[-1,-1]])
        np.testing.assert_array_equal(r["ties"],[3,0,0])
        self.assertEqual(r["radius"][0],1.)
        self.assertEqual(r["loss"][0],.4)
        self.assertTrue(np.isposinf(r["loss"][1]))

    def test_nonzero(self):
        self.assertEqual(self.example()["flipped"].sum(),3)
        self.assertEqual(self.example((5,4,1))["flipped"].sum(),4)

    def test_reject_bin(self):
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            self.example((2,1,384))

    def test_duplicate(self):
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            self.example((2,1,1))

    def test_unanswered(self):
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            self.example((6,0,0))

    def test_half_open(self):
        d = dict(pred=np.array([1,0]),rx=np.ones((2,2,384)),ry=np.ones((2,2,512)),
                 c=np.array([[0,2160],[120,80]]),s=np.array([[384,512],[10,10]]),
                 hip=np.zeros((2,2)),torso=np.ones(2))
        g = grid(d)
        self.assertTrue((g["i"]==0).all())
        np.testing.assert_array_equal(g["bin"][g["j"]==0],np.arange(192,384))
        np.testing.assert_array_equal(g["bin"][g["j"]==3],np.arange(256))

    def test_polynomial(self):
        rng = np.random.default_rng(11)
        x,h = rng.normal(size=(6,16)),np.arange(6)
        p = rng.normal(size=(13,3,152)),rng.uniform(.1,10,(13,3,152)),rng.normal(
            size=(13,3,152)),rng.normal(size=(13,3))
        d = dict(x=x,h=h,raw=cpu(x,h,p)[:,1])
        g = dict(i=rng.integers(6,size=123),j=rng.integers(4,size=123),u=rng.normal(size=123))
        z = x[g["i"]].copy()
        z[np.arange(123),8+g["j"]] = g["u"]
        np.testing.assert_allclose(quadratic(d,g,p),cpu(z,h[g["i"]],p)[:,1],atol=1e-11)
