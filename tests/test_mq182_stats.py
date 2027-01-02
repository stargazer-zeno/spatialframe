"""Test ambiguity versus certainty in MQ182. Run unittest discover -s tests."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq182_stats import ambiguity, assess, cues, stress, count_patterns, subject_effect, errors


class Resolution(unittest.TestCase):
    def setUp(self):
        self.local = np.tile([[1,1],[-1,1],[1,-1],[-1,-1]],(1,2,1,1))
        self.v = self.local.copy()
        self.kept = np.ones(self.v.shape[:-1],bool)
        self.obs = self.local[:,:,0].copy()

    def outcome(self):
        s,p,_,_ = assess(self.v,self.kept,self.local,self.obs)
        return int(s[0,0]),int(p[0])

    def test_true(self):
        self.assertEqual(self.outcome(),(5,5))

    def test_one_bit(self):
        self.obs[0,0,1] = 0
        self.assertEqual(self.outcome(),(4,4))

    def test_wrong(self):
        self.obs[0,0,1] = -1
        self.assertEqual(self.outcome(),(1,1))

    def test_wrong_but_right_answer(self):
        self.v[:] = 1
        self.obs[0,0,1] = -1
        self.assertEqual(self.outcome(),(2,2))

    def test_no_solution(self):
        self.kept[:,:,1:] = False
        self.obs[0,0,1] = -1
        self.assertEqual(self.outcome(),(0,0))

    def test_excluded_open(self):
        self.obs[0,0] = [-1,0]
        self.assertEqual(self.outcome(),(3,3))

    def test_tie_remains_open(self):
        self.obs[:] = 0
        self.v[:] = 1
        self.v[0,0,1,0] = 0
        self.assertEqual(self.outcome(),(4,4))

    def test_many_worlds_one_order(self):
        self.v[:] = 1
        self.obs[:] = 0
        self.assertEqual(self.outcome(),(5,5))
        self.assertEqual(count_patterns(self.v,self.kept),[0,2,0,0,0])

    def test_two_separate_flips(self):
        self.kept[:,:,3] = False
        q = ambiguity(self.v,dict(valid=self.kept,margins=self.v*30))
        self.assertTrue(q["flip"].all())
        self.assertFalse(q["shared"].any() or q["far"].any())

    def test_noise(self):
        z = stress(self.v,dict(valid=self.kept),self.local)
        for r in z["expected"]:
            self.assertAlmostEqual(r["definite_wrong"],1-(1-r["bit_flip"])**4)
            self.assertAlmostEqual(r["definite_right"],(1-r["bit_flip"])**4)

    def test_macro(self):
        v = subject_effect(np.array([0,0,1]),np.array([4,4,4]),np.array([5,5,4]))
        self.assertEqual((v["extra"],v["macro_pp"]),(2,50.))

    def test_donor(self):
        local = np.concatenate((self.local,-self.local))
        b = cues(local,np.array([1,0]))
        np.testing.assert_array_equal(b["shift"],-b["both"])

    def test_strata(self):
        m = np.array([[True,False],[True,True]])
        s = errors(np.array([1,2]),m,m,m*120)
        self.assertEqual((s["comparable"],s["missing"],s["mean_within_pp"]),(1,1,100.))
