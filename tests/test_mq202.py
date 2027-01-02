"""Check MQ202 pooled and clustered error metrics with synthetic arrays."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq202_stats import auc,review,sample_auc


class ErrorRank(unittest.TestCase):
    def test_order(self):
        self.assertEqual(auc(np.arange(3),np.array([True,False,False])),1.)
        self.assertEqual(auc(np.arange(3),np.array([False,False,True])),0.)

    def test_tie(self):
        e = np.array([True,False,False])
        self.assertEqual(auc(np.full(3,np.inf),e),.5)
        self.assertEqual(auc(np.array([np.inf,1,np.inf]),e),.25)

    def test_one_class(self):
        self.assertIsNone(auc(np.array([1.,2]),np.ones(2,bool)))
        self.assertIsNone(auc(np.array([]),np.array([],bool)))

    def test_missing(self):
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
            auc(np.array([np.nan,1.]),np.array([True,False]))

    def test_budget(self):
        y = np.array([True,True,False,False])
        r = review(np.array([0,1,1,2]),y,2)
        self.assertEqual(r,dict(budget=2,strict=1,tied=2,errors=1.5))

    def test_budget_infinite(self):
        y = np.array([False,True,False,True])
        r = review(np.full(4,np.inf),y,1)
        self.assertEqual(r["errors"],.5)

    def test_weighted(self):
        x = np.array([[1.,0.],[5.,4.],[2.,2.],[2.,3.],[4.,1.]])
        e = np.array([True,False,True,True,False])
        h = np.array([0,0,1,1,2])
        w = np.array([[1,1,1],[0,3,0],[0,0,3],[2,0,1],[0,1,2]])
        a,ok = sample_auc(x,e,h,w)
        np.testing.assert_array_equal(ok,[True,False,False,True,True])
        for row,mult in zip(a,w[ok],strict=True):
            ids = np.repeat(np.arange(len(h)),mult[h])
            np.testing.assert_allclose(row,[auc(col[ids],e[ids]) for col in x.T])

    def test_cross_person(self):
        x = np.array([[2.],[3.],[0.],[1.]])
        e = np.array([True,False,True,False])
        h = np.array([0,0,1,1])
        a,_ = sample_auc(x,e,h,np.array([[1,1]]))
        self.assertEqual(a[0,0],.75)
