"""Synthetic leakage, regularization and conservative-selection regression checks.

Usage: unittest discovery. No model/GPU inputs; tests constrain fitting and routing.
"""
import unittest
import numpy as np
from mirrorframe.conservative_router import ridge, predict, select

class ConservativeTests(unittest.TestCase):
    def test_ridge_stationarity_and_held_normalization(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(25,39));y=rng.normal(size=25)
        h=ridge(x,y,[32,33],.2)
        self.assertTrue(np.allclose(h['mean'],x[:,[32,33]].mean(0)))
        z=(x[:,[32,33]]-h['mean'])/h['std'];res=z@h['weight']+h['bias']-y
        self.assertLess(np.max(np.abs(z.T@res/25+.2*np.array(h['weight']))),1e-10)
        self.assertLess(abs(res.mean()),1e-10)

    def test_threshold_is_used_and_ties_do_not_call(self):
        h=dict(columns=[32],mean=[0.],std=[1.],weight=[1.],bias=0.,threshold=.05)
        x=np.zeros(39);x[32]=.05
        self.assertFalse(predict(h,x)['call']);self.assertEqual(predict(h,x)['probability'],.5)
        x[32]=.051;self.assertTrue(predict(h,x)['call'])
        self.assertFalse(predict({'no_call':True},x)['call'])

    def test_no_positive_stable_candidate_falls_back(self):
        r=dict(gain=1,pair_gain=0,fold_gains=[1,-1,-1,1,1],calls=20,columns=[32],penalty=.2,threshold=0.)
        self.assertIsNone(select([r]));r['fold_gains']=[1,0,0,0,0]
        self.assertIs(select([r]),r)
