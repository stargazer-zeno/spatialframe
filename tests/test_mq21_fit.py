"""Synthetic checks for MQ21 training. Use unittest discover -s tests -p 'test_mq21_fit.py'.

Exercise sign conventions, matched interventions, fold isolation and the full
ridge solution with a separately constructed least-squares system.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq21_data import geometry
from mq21_fit import (TRANSFER, design, incremental, observe, rotate, signals, solve, transfer)
from mq16_order import train_views


class SignedFit(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(301)
        self.x = g.normal(size=(24,2,7))
        self.y = np.tile([-1,1],12)
        self.ids = np.arange(0,24,3)
        self.folds = np.arange(24)//6
        self.v = g.normal(size=(len(self.ids),3,2,7))
        self.d = self.v[:,2]-self.v[:,1]

    def test_ordinary_unchanged(self):
        w,b = train_views(self.x[:,0],self.x[:,1],self.y)
        fit,_ = solve(self.x,self.y,self.ids,None)
        np.testing.assert_allclose(fit,np.r_[w,b],atol=1e-10)

    def test_every_augmented_solution(self):
        m = self.x.mean(axis=1)
        scale = np.linalg.norm(m-m.mean(axis=0))/np.sqrt(len(m))
        view = signals(self.v)
        donor = rotate(np.arange(len(self.ids)))
        view.update(minus=-self.d,penalty=self.d,mismatch=self.d[donor])
        for name,d in view.items():
            rows,targets = [],[]
            for i,(x,y) in enumerate(zip(self.x,self.y)):
                for j in (0,1):
                    z = np.r_[x[j],1.]
                    if i in self.ids:
                        diff = np.r_[d[list(self.ids).index(i),j],0.]
                        if name=="penalty":
                            rows.append(diff/2)
                            targets.append(0)
                        else:
                            rows.extend([z/2,(z+diff)/2])
                            targets.extend([y/2,y/2])
                            continue
                    rows.append(z/np.sqrt(2))
                    targets.append(y/np.sqrt(2))
            gold = np.linalg.lstsq(np.vstack([rows,scale*np.eye(7,8)]),
                                   np.r_[targets,np.zeros(7)],rcond=None)[0]
            got,_ = solve(self.x,self.y,self.ids,d,name=="penalty")
            np.testing.assert_allclose(got,gold,atol=1e-10)

    def test_symmetric_loss(self):
        def loss(d,penalty):
            x,y,w,b = design(self.x,self.y,self.ids,d,penalty)
            return w@(x@np.arange(7)+1.8*b-y)**2
        self.assertAlmostEqual((loss(self.d,False)+loss(-self.d,False))/2,loss(self.d,True))

    def test_outer_data_isolation(self):
        def run():
            return transfer(self.x,self.y,self.folds,np.arange(len(self.y)),self.ids,self.v,
                            0,np.ones(8))[0]
        initial=run()
        self.v[self.folds[self.ids]==0] = np.nan
        self.y[:6] *= -1
        self.x[:6] = np.nan
        changed=run()
        for name in TRANSFER:
            np.testing.assert_array_equal(changed[name],initial[name])

    def test_donor_avoids_same_prompt(self):
        g=np.array(list('aabcaabbc'))
        j=rotate(g)
        np.testing.assert_array_equal(np.sort(j),np.arange(len(g)))
        self.assertTrue(np.all(g[j]!=g))
        with self.assertRaises(ValueError):
            rotate(np.array(list('aaab')))

    def test_frozen_head_identity(self):
        # For held==2 only training sets drawn from {0,1,3} may be accessed.
        p={"train_"+k:np.arange(10,dtype=float) for k in ["01","03","13","013"]}
        folds=self.folds[self.ids]
        a=self.y[self.ids]
        first,_=observe(self.v,a,folds,2,p)
        a[folds==2]*=-1
        second,_=observe(self.v,a,folds,2,p)
        for k in first:
            np.testing.assert_array_equal(first[k],second[k])

    def test_increment_sign_and_collinearity(self):
        g=np.random.default_rng(442)
        x=g.normal(size=(32,3,2))
        y=np.tile([-1.,1.],16)
        x[:,2]=x[:,1]+2*y[:,None]
        pred,info=incremental(x,y,x)
        self.assertGreater(info["plus"][-1],0)
        np.testing.assert_allclose(pred["plus"],np.broadcast_to(y[:,None],(32,2)),atol=1e-10)
        np.testing.assert_allclose(pred["plus"]+pred["minus"],2*pred["calibrated"])
        x[:,2]=x[:,1]+2*x[:,0]+4
        pred,info=incremental(x,y,x)
        self.assertEqual(info["plus"][-1],0)
        np.testing.assert_allclose(pred["plus"],pred["calibrated"])

    def test_bad_mask_rejected(self):
        row=dict(points=[[2,3],[7,8]], masks=dict(hand0=[1,2,3], hand1=[6,7,3],
                 hand_ref0=[12,7,3], hand_ref1=[0,8,3]))
        self.assertEqual(geometry([row])["reference_reversal"],1)
        row["masks"]["hand_ref0"]=[2,3,3]
        with self.assertRaises(ValueError):
            geometry([row])
