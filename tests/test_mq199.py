"""Synthetic checks of MQ199 marginal effects, transfers and one-camera controls."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq199_stats import paired_grid, marginal, attribute, transfers, differences


class Decomposition(unittest.TestCase):
    def setUp(self):
        self.parts = [(np.arange(8)&j)>0 for j in (1,2,4)]

    def test_single_cause(self):
        t,k,a = self.parts
        plus,minus,net = marginal(np.stack([k,~a],1))
        np.testing.assert_array_equal(net,[[0,0],[6,0],[0,-6]])
        self.assertEqual((plus.sum(),minus.sum()),(6,6))

    def test_two_cause(self):
        t,k,a = self.parts
        score = (t&k)[:,None]
        v,net = attribute(score,np.array([0]))
        np.testing.assert_array_equal(net[:,0],[3,3,0])
        self.assertEqual(v["dividends"]["TK"]["net"],1)

    def test_triple(self):
        t,k,a = self.parts
        score = (t&k&a)[:,None]
        np.testing.assert_array_equal(marginal(score)[2][:,0],[2,2,2])
        self.assertEqual(differences(score)[7,0],1)

    def test_compensation(self):
        t,k,a = self.parts
        score = (t^k)[:,None]
        v,net = attribute(score,np.array([0]))
        np.testing.assert_array_equal(net,0)
        self.assertEqual(v["shapley"]["T"]["gained"],.5)
        self.assertEqual(v["dividends"]["TK"]["net"],-2)

    def test_macro(self):
        t,k,a = self.parts
        v,_ = attribute(np.stack((t,t,~t),axis=1),np.array([0,0,1]))
        self.assertEqual(v["shapley"]["T"]["macro_pp"],0.)
        self.assertEqual(v["shapley"]["T"]["net"],1.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            marginal(np.ones((7,2),bool))

    def test_sides(self):
        x = np.arange(32).reshape(8,4)
        np.testing.assert_array_equal(paired_grid(x,"left")[2],[[8,1],[10,3]])
        np.testing.assert_array_equal(paired_grid(x,"right")[2],[[0,9],[2,11]])
        np.testing.assert_array_equal(paired_grid(x,"both")[2],[[8,9],[10,11]])

    def test_recovery(self):
        y = np.ones((4,2),int)
        old = np.array([[-1,1],[1,-1],[1,1],[1,1]])
        ref = np.array([[1,1],[1,-1],[1,1],[-1,1]])
        z = np.array([[1,1],[1,1],[1,0],[-1,1]])
        v = transfers(z,old,ref,y,np.array([0,0,1,1]),True)
        self.assertEqual([v[k] for k in ("recovered","other_gains","prior_kept_now_lost",
                "prior_wrong_now_lost","loss_common","gain_common")],[1,1,1,1,1,2])
        self.assertEqual(v["uncertainty"]["p"],1.)
        self.assertEqual(v["replaced"]["incomplete"],1)


if __name__=="__main__":
    unittest.main()
