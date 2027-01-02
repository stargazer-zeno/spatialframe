"""Synthetic integrity checks for the MQ206 CPU refit, routing and paired metrics.

Run unittest discovery with test_mq206*.py. All inputs are generated locally.
"""
import unittest
import numpy as np
from mq206_check import moments,recompute
from mq206_stats import combine,compare,summary,report
from mq206_fit import prepare


class Comparisons(unittest.TestCase):
    def test_basis(self):
        x = np.arange(12.).reshape(-1,1)
        mu,sd,w,b = recompute([moments(v,3*v[:,0]+4) for v in np.split(x,3)])
        self.assertAlmostEqual(b,20.5)
        self.assertAlmostEqual(mu[0],5.5)
        self.assertAlmostEqual(sd[0],np.std(x))
        self.assertAlmostEqual(w[0],3/1.001)

    def test_constant(self):
        mu,sd,w,b = recompute([moments(np.ones((8,2)),np.arange(8))])
        np.testing.assert_array_equal(w,[0,0])
        np.testing.assert_array_equal(sd,[1,1])

    def test_swap(self):
        pred = np.array([[[1,0,1,-1]],[[-1,1,0,1]],[[1,1,1,1]]])
        z = combine(pred,np.zeros((1,4),int))
        np.testing.assert_array_equal(z[0,0],[[1,1],[1,1]])
        np.testing.assert_array_equal(z[0,1],[[-1,0],[0,-1]])
        np.testing.assert_array_equal(z[0,2],1)
        np.testing.assert_array_equal(z[0,3],0)

    def test_odd(self):
        with self.assertRaises(ValueError):
            combine(np.ones((3,1,3)),np.zeros((1,3)))

    def test_sign(self):
        uv = np.ones((1,8,2))
        uv[:,2:4,1] += 2
        uv[:,7,1] += 1
        self.assertEqual(prepare(uv,np.ones((1,8),bool))[2][0],1)

    def test_changes(self):
        y = np.ones((4,2),int)
        a = np.array([[1,1],[0,1],[-1,1],[1,1]])
        b = np.array([[1,-1],[1,1],[1,-1],[1,1]])
        q = compare(a,b,y,np.array([True,False,True,True]))
        self.assertEqual((q["gain"],q["loss"],q["net"],q["joint_net"]),(1,1,0,1))
        self.assertEqual((q["changed_times"],q["changed_views"],q["changed_both_fail"]),(3,4,1))

    def test_missing(self):
        s = summary(np.zeros((4,3,2),int),np.zeros((3,2),int),np.ones(3,bool))
        m = s["methods"]["same"]
        self.assertEqual((m["both"],m["four"],m["missing"],m["incomplete"]),(0,0,6,3))

    def test_empty(self):
        s = summary(np.zeros((4,0,2),int),np.zeros((0,2),int),np.ones(0,bool))
        self.assertEqual(s["change"]["net"],0)

    def test_group(self):
        y = np.ones((130,2,2),int)
        z = np.ones((3,4,130,2),int)
        z[0,1,:10,0] = -1
        flags = np.ones((2,260),int)
        flags[1,0] = -1
        r = report(z,y[:,:,0][None].repeat(3,0),y,flags,dict(reverse=np.zeros(130,bool)))
        self.assertEqual(r["primary"]["total"],-10)
        self.assertAlmostEqual(r["primary"]["macro_pp"],-100/13)
        self.assertEqual(r["largest"]["sets"]["conflict"]["n"],1)
        self.assertEqual(r["projection"]["sets"]["conflict"]["n"],0)
