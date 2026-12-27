"""Counterexamples for MQ81 leakage, camera signs, ray ambiguity and grouped support.

python -B -m unittest discover -s tests -p 'test_mq81*.py' -v
"""
from pathlib import Path
import json
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq81_data import training, paths, camera
from mq81_views import (ambiguity, alternate, codes, decision, matched, paired, project,
                        summarize)


class Inputs(unittest.TestCase):
    def test_whitelist(self):
        clips = training("x,a,train,all\ny,b,val,all\nz,c,test,mid")
        cameras, bodies = paths(["x"],clips)
        self.assertEqual((len(cameras),len(bodies)),(3,1))
        self.assertEqual(list(bodies),["ASPset-510/trainval/joints_3d/x/x-a.c3d"])

    def test_leak_and_dup(self):
        for row in ("x,b,val,all", "x,a,train,all", "x,b,train,left", "x,../c,train,all"):
            with self.assertRaises(ValueError):
                training("x,a,train,all\n"+row)

    def test_improper_rotation(self):
        cfg = dict(intrinsic_matrix=np.eye(3,4).tolist(),
                   extrinsic_matrix=np.diag([1,-1,1,1]).tolist())
        with self.assertRaises(ValueError):
            camera(json.dumps(cfg))


def scene():
    x = np.array([[[0.,0.,3000.],[600.,-120.,2500.],
                   [0.,-320.,2900.],[600.,-480.,2200.]]])
    E = np.tile(np.eye(3,4),(1,3,1,1))
    E[0,1,:3,:3] = [[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]]
    E[0,1,:,3] = [3000,0,2500]
    K = np.tile([[1000.,0.,1920.],[0.,1000.,1080.],[0.,0.,1.]],(1,3,1,1))
    return dict(x=x, K=K, E=E, subject=np.array([0]), frame=np.array([0]),
                clip=np.array([0]), ok=np.ones((1,4),bool))


class Geometry(unittest.TestCase):
    def test_camera_rotation(self):
        d = scene()
        p,_ = project(d)
        np.testing.assert_allclose(p["dz"], [[500,-600,500]])
        self.assertTrue((p["dy"]<0).all())
        np.testing.assert_array_equal(summarize(d,p)[0],[[1,1,4]])

    def test_missing_point(self):
        d = scene()
        d["ok"][0,1] = False
        p,_ = project(d)
        self.assertFalse(summarize(d,p)[0].any())

    def test_outside(self):
        d = scene()
        d["x"][0,0,0] = -8000
        p,_ = project(d)
        self.assertFalse(p["inside"].any())

    def test_exact_cutoffs(self):
        d = scene()
        p,_ = project(d)
        p["dy"][:] = [5,-5,4.99]
        p["dz"][:] = [100,-100,200]
        np.testing.assert_array_equal(summarize(d,p)[0], [[3,0,0]])

    def test_two_views_wrong(self):
        t = np.array([[True,False,True]])
        v = paired(~t,t,np.ones((1,3),bool))
        self.assertEqual((v["both"],v["both_wrong"],v["transition"]), (0,3,3))

    def test_four_cases(self):
        z = np.array([[0,1,0],[1,1,1],[0,1,1],[1,1,1]],bool)
        y = np.array([[1,1,1],[1,0,1],[1,0,1],[1,1,1]],bool)
        np.testing.assert_array_equal(codes(z,y)[:,0], [1,2,3,4])

    def test_positive_alternative(self):
        a = np.array([[[0.,0.,2000.],[0.,0.,2300.]]])
        k = np.array([[[0.,0.,2400.],[0.,0.,2600.]]])
        np.testing.assert_allclose(alternate(a,k),[[2800,2900]])
        self.assertTrue(ambiguity(a,k,np.array([True]))[0][0])

    def test_reject_behind_camera(self):
        a = np.array([[[0.,0.,2000.],[0.,0.,2300.]]])
        k = a.copy()
        k[0,1,2] = 500
        self.assertFalse(ambiguity(a,k,np.array([True]))[0][0])


class Groups(unittest.TestCase):
    def test_same_clip_same_pair_different_seconds(self):
        d = dict(clip=np.array([1,1,1,2]), frame=np.array([0,49,50,51]), subject=np.zeros(4,int))
        ab = np.array([[1,0,0],[2,0,0],[0,2,0],[2,0,0]])
        self.assertEqual(matched(ab,d)["clips"],0)
        ab[2,0] = 2
        self.assertEqual(matched(ab,d)["clips"],1)

    def test_decision_does_not_pool_cases(self):
        def group():
            return dict(people=10,clips=100,cameras=3,peak=.20,pairs=1000,
                        low=dict(both=0),plane=dict(both=1))
        v = dict(combined=dict(strata=dict(A=group(),B=group())),
                 matched=dict(people=8,clips=23))
        s = dict(combined=dict(strata=dict(A=group(),B=group())))
        self.assertTrue(decision(v,s)["support"])
        s["combined"]["strata"]["B"]["clips"] = 0
        self.assertFalse(decision(v,s)["support"])


if __name__ == "__main__":
    unittest.main()
