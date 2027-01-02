"""MQ184 probability, fallback and paired transfer checks. Use unittest discover."""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq184_stats import directions, law, joint, FACTORS, SCENARIOS, uncertainty


class States(unittest.TestCase):
    def test_probabilities(self):
        for key in SCENARIOS:
            p = law(key)
            self.assertAlmostEqual(float(p.sum()),1)
            self.assertTrue((p>=0).all())

    def test_stress(self):
        p = law("stress")
        for f,x in ((1,.6),(-1,.15),(0,.25)):
            self.assertAlmostEqual(p[FACTORS[:,0]==f].sum(),x)

    def test_together(self):
        p = law("jointFlip")
        self.assertEqual(p[FACTORS.prod(1)<0].sum(),0)
        self.assertAlmostEqual(p[FACTORS[:,0]==-1].sum(),.15)

    def test_no_signal(self):
        s = np.ones((1,3,2))
        d = dict(s=s,y=s,delayed=s)
        raw = dict(amplitude=np.full((1,3,5,2),9.),base=-s)
        result = directions(d,raw)
        np.testing.assert_array_equal(result[...,law("none").argmax()],-1)

    def test_same_variates(self):
        ok = np.zeros((1,2,3,9),bool)
        ok[:,:,:,FACTORS[:,0]>0] = True
        both,common,*_ = joint(ok,np.ones((1,2),bool),(0,1),law("stress"))
        np.testing.assert_allclose(both,.36)
        np.testing.assert_allclose(common,both)

    def test_disjoint(self):
        ok = np.zeros((1,2,3,9),bool)
        ok[:,:,1] = FACTORS[:,0]<0
        ok[:,:,2] = FACTORS[:,0]>0
        both,common,*_ = joint(ok,np.ones((1,2),bool),(0,1),law("stress"))
        self.assertAlmostEqual(common[0,1],0.)
        self.assertAlmostEqual(both[0,1],.15**2)

    def test_body_gate(self):
        ok = np.ones((2,2,3,9),bool)
        both,_,cam,*_ = joint(ok,np.array([[1,0],[1,1]],bool),(0,1),law("stress"))
        np.testing.assert_allclose(both[0],0.)
        np.testing.assert_allclose(cam[0],1.)

    def test_coin(self):
        self.assertAlmostEqual(uncertainty(np.zeros(13))["flip_p"],1.)
        self.assertAlmostEqual(uncertainty(np.ones(13))["flip_p"],2/8192)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            law("unregistered")
