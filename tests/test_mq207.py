"""Check MQ207 model indexing, analytic controls and group handling.

Run unittest discovery with test_mq207.py. No access to reference assets.
"""
import unittest
import numpy as np
from mq207_check import solve,predict
from mq207_stats import combine,summary,masks,report


class Controls(unittest.TestCase):
    def test_unpenalized(self):
        g = np.diag([4.,4.])
        h = np.array([1.,20.])
        d = np.diag([4.,0.])
        r = np.array([5.,0.])
        a = solve([(g,h,d,r,-r,g,2*h)])
        np.testing.assert_allclose(a[1],[5,5,5,5,10])
        self.assertGreater(a[0,1],a[0,0])
        self.assertGreater(a[0,0],a[0,2])
        self.assertLess(a[0,3],0)
        self.assertAlmostEqual(a[0,4],2*a[0,0])

    def test_subject(self):
        w = np.zeros((13,2,153,5))
        w[:,:,-1,:] = np.arange(13)[:,None,None]
        ids = np.array([3,0,2])
        b = predict(w,np.zeros((2,3,16)),ids)
        self.assertEqual(b.shape,(5,2,2,3))
        np.testing.assert_array_equal(b[4,1,1],ids)

    def test_swap(self):
        v = np.ones((5,2,1,4),int)
        v[:,1] = -1
        v[1,0,0,0] = 0
        z = combine(v)
        np.testing.assert_array_equal(z[0,0,1],[[0,-1],[1,-1]])
        np.testing.assert_array_equal(z[0,1,1],[[-1,1],[-1,1]])

    def test_odd(self):
        with self.assertRaises(ValueError):
            combine(np.ones((5,2,1,3)))

    def test_missing(self):
        r = summary(np.zeros((5,3,2)),np.zeros((3,2)),np.ones(3,bool))
        q = r["methods"]["shift"]
        self.assertEqual([q["both"],q["four"],q["missing"]],[0,0,6])

    def fixture(self):
        return dict(y=np.ones((130,2,2),int),flags=np.ones((2,260),int),
                    body=np.ones((3,130,2),int),heights=np.ones((3,260),int),
                    reverse=np.zeros(130,bool),same=np.zeros(130,bool),other=np.ones(130,bool))

    def test_reversal(self):
        e = self.fixture()
        e["y"][:4,0,1] = -1
        e["reverse"][0] = True
        e["heights"][0,2] = 0
        e["heights"][0,4] = -1
        m = masks(e,0)
        self.assertEqual(list(np.flatnonzero(m["height_fixed_reverse"])),[0,3])
        self.assertEqual(list(np.flatnonzero(m["strong_fixed"])),[0])

    def test_primary(self):
        z = np.ones((3,2,5,130,2),int)
        z[0,1,1,:10] = -1
        z[1,1,1] = -1
        r = report(z,self.fixture())
        self.assertEqual(r["primary"]["total"],-10)
        self.assertEqual(r["center"]["same"]["tests"]["base"]["total"],0)
