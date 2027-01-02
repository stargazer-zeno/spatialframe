"""Synthetic and exhaustive checks for partial depth observations and paired effects."""
from pathlib import Path
from itertools import product
import sys
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))

from mq180_data import sign, EPS
from mq191_input import arms, same, consensus
from mq191_apply import close, decisions, invariants, validate
from mq191_audit import direct, weighted
from mq191_stats import (contributions, counts, cohorts, change, evaluate,
                         signs, omitted)
from mq191_reference import macro


def example():
    pred = np.ones((8,6,8),int)
    y = np.ones((6,8),int)
    pred[:,1,2] = -1
    pred[5:,1,2] = 1
    pred[:,4,2] = 0
    return pred,y


class Depth(unittest.TestCase):
    def test_sign_decision(self):
        same(sign(np.array([-2*EPS,-EPS,0.,EPS,2*EPS])),[-1,0,0,0,1])
        with self.assertRaises(ValueError):
            sign(np.array([np.nan]))

    def test_flip_without_coverage_change(self):
        a,b = np.array([[1,-1]]),np.array([[-1,1]])
        z = arms(a,b)
        for j in range(8):
            same(z[j],b if j>=4 else a)

    def test_exhaustive(self):
        data = np.asarray(list(product([-1,0,1],repeat=4))).reshape(-1,2,2)
        u = direct(data)
        same(u[1]!=0,u[5]!=0)
        same(u[0],data[:,0])
        same(u[7],data[:,1])

    def test_simultaneous_changes(self):
        z = arms(np.array([[1,0],[1,-1]]),np.array([[0,1],[-1,0]]))
        same(z[1],[[0,0],[1,0]])
        same(z[2],[[1,1],[1,-1]])
        same(z[5],[[0,0],[-1,0]])

    def test_invalid(self):
        for x in (np.array([0,2]),np.array([0,1,0])):
            with self.assertRaises(ValueError):
                arms(x,x)
        with self.assertRaises(ValueError):
            consensus(np.ones((2,3),int))

    def test_compatibility(self):
        same(consensus(np.array([[-1,1,0,1],[-1,-1,0,1]])),[-1,0,0,1])

    def test_errors(self):
        v = signs(np.array([[[1,1],[-1,1]],[[-1,0],[1,-1]]]),np.array([[-1,1],[-1,1]]))
        same([v["fixed"],v["broken"],v["added"],v["lost"]],[1,1,1,0])
        same(v["common_correct"],[2,2])

    def test_ineligible(self):
        g = np.array([[False,True]])
        p = decisions(np.ones((8,1,2,8)),g)
        same(p[:,:,0],np.zeros((8,1,8)))
        invariants(p,g,np.zeros((8,1,2,2),int))

    def test_pinned_anchor(self):
        w = np.ones((2,2,2,2,4),int)
        a = dict(raw=w,stable=consensus(w),good=np.ones((2,2),bool))
        b = dict(table=np.ones((8,2,8)),margin=np.ones((1,2,2,8)),pred=np.ones((1,2,2,9),int))
        z = np.ones((8,2,2,8))
        validate(a,z,b)
        b["margin"][0,1,0,2] = -1
        with self.assertRaises(AssertionError):
            validate(a,z,b)

    def test_disallow_zero_crossing(self):
        with self.assertRaises((AssertionError,ValueError)):
            close(np.array([EPS+1e-10]),np.array([EPS-1e-10]))


class Pairs(unittest.TestCase):
    def test_every_binary_table(self):
        x = np.array(list(product([0,1],repeat=8))).T
        n = contributions(x)
        same(n,weighted(x))
        same(n.sum(0),6*(x[7]-x[0]))

    def test_no_change_and_synergy(self):
        v = np.zeros((8,2),int)
        v[-1,1] = 1
        same(contributions(v),[[0,2],[0,2],[0,2]])

    def test_nonbinary(self):
        with self.assertRaises(ValueError):
            contributions(np.full(8,2))

    def test_joint_denominator(self):
        p,y = example()
        z = evaluate(p,y)
        same(z["hit"][[0,5],:,2],[[0,1,0],[1,1,0]])
        same(z["available"][0,:,2],[1,1,0])

    def test_availability(self):
        x,y = np.array([False,True]),np.array([True,False])
        same(change(x,y,~y,~x),[1,1,0,0,0])

    def test_y_never_uses_sign(self):
        p,y = example()
        p[4,0,6] = -1
        with self.assertRaises((AssertionError,ValueError)):
            evaluate(p,y)

    def test_empty(self):
        p,y = example()
        e = np.zeros(3,bool)
        c = np.arange(3)
        m = cohorts(c,e,e)
        r = counts(p,y,np.zeros((6,2,4),int),np.ones((6,2),int),c,m)
        self.assertEqual(r["groups"]["reverse"]["n"],0)
        self.assertEqual(macro(p,y,c,e),dict(eligible=[],mean=None))
        self.assertIsNone(omitted({},[{}]))
        same(m["unseen_people"],[0,0,1])

    def test_equal_subjects(self):
        p,y = example()
        z = macro(p,y,np.array([0,0,1]),np.ones(3,bool))
        same(z["mean"],[-.75,-.5,-.5,.25,.25])

    def test_group_conflict(self):
        z = np.ones(3,bool)
        with self.assertRaises(ValueError):
            cohorts(np.arange(3),z,z)
