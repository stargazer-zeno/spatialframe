"""Synthetic checks for MQ208. Run unittest discovery with test_mq208.py.

Use toy camera and body signs including unanswerable and swapped pairs.
"""
import unittest
import numpy as np
from mq208_score import groups
from mq208_stats import outcomes,counts,summary,tests,interval,combine


class Endpoints(unittest.TestCase):
    def test_body_first(self):
        y = np.array([[[1,-1],[1,1]],[[1,1],[1,1]]])
        c,b = y[:,:,1],y[:,:,0]
        np.testing.assert_array_equal(outcomes(c,b,y)[1],[1,1])
        np.testing.assert_array_equal(outcomes(c,b,y)[2],[0,1])
        np.testing.assert_array_equal(outcomes(b,c,y)[2],[1,1])

    def test_missing(self):
        y = np.zeros((1,2,2),int)
        r = counts(y[:,:,0],y[:,:,0],y)
        self.assertEqual((r["matched"],r["swapped"],r["missing"],r["incomplete"]),(0,0,2,1))

    def test_swap_sides(self):
        v = np.ones((5,2,2,4),int)
        v[:,1] = -1
        v[4,1,0,0] = 0
        z = combine(v)
        np.testing.assert_array_equal(z[0,1,4],[[0,1],[-1,1]])
        np.testing.assert_array_equal(z[0,0,4],[[1,-1],[1,-1]])

    def test_margins(self):
        u = np.full((3,2,2),100.)
        u[0,0,0] = -100
        u[1,1,1] = 99
        g = groups(u)
        np.testing.assert_array_equal(g["reverse"],[1,0,0])
        np.testing.assert_array_equal(g["other"],[0,1,0])
        np.testing.assert_array_equal(g["same"],[0,0,1])

    def test_primary(self):
        z = np.ones((5,78,2),int)
        z[0,:6,1] = 0
        z[1] = -1
        z[4,-2:] = -1
        y = np.ones((78,2,2),int)
        b = y[:,:,0].copy()
        b[:6] = -1
        s = summary(z,b,y)
        self.assertEqual(s["change"]["net"],4)
        r = tests(z,b,y)
        self.assertEqual(r["augment"]["total"],4)
        self.assertAlmostEqual(r["augment"]["macro_pp"],400/78)
        self.assertEqual(r["augment"]["people"],[1,11,1])
        self.assertEqual(r["joint"]["total"],-2)

    def test_uncertainty(self):
        r = interval(np.full(78,-1))
        self.assertEqual(r["uncertainty"]["p"],2/8192)
        self.assertAlmostEqual(r["macro_pp"],-100)
        with self.assertRaises(ValueError):
            interval(np.zeros(130))

    def test_empty(self):
        z = np.zeros((5,0,2),int)
        q = summary(z,z[0],np.zeros((0,2,2),int))
        self.assertEqual(q["change"]["net"],0)
