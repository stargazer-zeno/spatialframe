"""Synthetic checks for MQ204 lock, sign, masking controls and within-view analysis.
Run unittest discovery with test_mq204*.py before opening the archive.
"""
import unittest
import numpy as np
from mq204_lock import differences,choose
from mq204_stats import paired,panel,marginal


class Occlusion(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((2,4,3))
        self.z[0,:,0] = [1,4,7,5]
        self.z[1,:,1] = [1,3,3,2]
        self.boxes = [(0,0,20,20),(2,2,5,6),(2,3,18,18),(4,2,11,10)]
        self.valid = np.array([True,False,True])

    def test_sign(self):
        np.testing.assert_array_equal(differences(self.z),[[3,-2,1,4],[-2,1,-1,-3]])

    def test_foreign(self):
        self.z[:,:,2] = -10
        self.test_sign()

    def test_remap(self):
        ids,_ = choose(self.boxes,self.valid,differences(self.z))
        self.assertEqual(ids,[1,3,1,1])

    def test_fallback(self):
        ids,reasons = choose(self.boxes,self.valid,np.zeros((2,4)))
        self.assertEqual(ids,[3]*4)
        self.assertEqual(reasons,["tie"]*4)

    def test_single(self):
        self.assertEqual(choose(self.boxes,np.array([False,True,False]),np.ones((1,4)))[0],[2]*4)

    def test_drop(self):
        p = panel(np.ones((2,3)),self.z)
        np.testing.assert_array_equal(p[:,3]-p[:,4],p[:,5])
        np.testing.assert_array_equal(p[:,5:],differences(self.z)[:,:2])

    def test_reference(self):
        d = np.array([[3.],[5.]])
        self.assertEqual(paired(d,self.valid,2)[0],"ineligible")
        self.assertEqual(paired(d,self.valid,0)[0],"unresolved")
        self.assertEqual(paired(d[:1],np.array([True]),1)[0],"no_rival")
        np.testing.assert_array_equal(paired(d,self.valid,3)[1],[[5.],[3.]])

    def test_rivals(self):
        q = paired(np.arange(4.)[:,None],np.ones(4,bool),4)[1]
        np.testing.assert_array_equal(q,[[3.],[1.]])

    def test_weight(self):
        s = marginal(np.array([[1,0],[2,1],[0,1]]),np.array([0,0,1]))
        self.assertAlmostEqual(s["delta"],1/3)
        self.assertAlmostEqual(s["macro"],0)
        self.assertEqual((s["win"],s["tie"],s["lose"]),(2,0,1))
