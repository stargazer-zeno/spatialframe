"""Synthetic MQ82 tests of logit conventions, coupling and whole-photo sensitivity.

python -B -m unittest discover -s tests -p 'test_mq82*.py' -v
No historical training data is required.
"""
from itertools import combinations,product
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import mq82_model as net
from mq82_fit import predict
from mq82_score import components,joint_delta,supplied
from mq82_prepare import inputs


def source():
    rng = np.random.default_rng(82)
    v = [rng.normal(size=(5,4)),rng.normal(size=(5,4)),np.ones((5,1))]
    return v,np.array([1,-1,1,1,-1]),np.array([1,1,-1,1,-1])


class Energy(unittest.TestCase):
    def test_gradient(self):
        x,y,h = source()
        for k in net.NAMES:
            loss,_ = net.objective(net.features(*x,k),y,h,k)
            w = np.arange(1.,7.)/6
            numeric = np.array([(loss(w+v)[0]-loss(w-v)[0])/2e-5 for v in np.eye(6)*1e-5])
            np.testing.assert_allclose(loss(w)[1],numeric,atol=1e-7,rtol=0)

    def test_row_perturbation(self):
        x,y,h = source()
        f = net.features(*x,"R")
        loss,delta = net.objective(f,y,h,"R")
        w = np.array([-.2,1.,-1.,.4,.4,.7])
        values = []
        for n in range(3):
            for subset in combinations(range(5),n):
                z = h.copy()
                z[list(subset)] *= -1
                shifted,_ = net.objective(f,y,z,"R")
                values.append(shifted(w)[0])
        self.assertAlmostEqual(max(values),loss(w)[0]+net.worst(delta@w,2))
        self.assertEqual(net.worst(np.array([-1,-2,-3]),2),0)

    def test_no_flip_is_ordinary(self):
        x,y,h = source()
        w = np.arange(6)*.2
        for k in ["J","R"]:
            f = net.features(*x,k)
            loss,jump = net.objective(f,y,h,k)
            q = net.joint(w,f)
            match = (net.Y==y[:,None])&(net.H==h[:,None])
            correct = (q*match[:,None]).sum(-1)
            self.assertAlmostEqual(loss(w)[0]+net.worst(jump@w,0),
                                   -np.log(correct).sum()/4+.5*(w@w))

    def test_swap_candidates(self):
        m,d,p = source()[0]
        w = np.arange(1.,7.)/7
        for k in net.NAMES:
            q = net.joint(w,net.features(m,d,p,k))
            swapped = net.joint(w,net.features(-m,d,-p,k))
            np.testing.assert_allclose(q,swapped[...,::-1])

    def test_flip_pair_ignores_interaction(self):
        m,d,p = source()[0]
        w = np.arange(6)/7
        f = net.features(m,d,p,"J")
        q = net.joint(w,f)
        w[4:] += .9
        alt = net.joint(w,f)
        np.testing.assert_allclose(q[...,3]/q[...,0],alt[...,3]/alt[...,0])
        self.assertFalse(np.allclose(q@net.Y,alt@net.Y))

    def test_coordinate_collapse(self):
        m,d,p = source()[0]
        w = np.array([0.,0.,1.2,0.,.5,.9])
        f = net.features(m,d,p,"R")
        q = net.joint(w,f)
        np.testing.assert_allclose(q@net.A,(q@net.H)*(q@net.Y),atol=1e-13)
        np.testing.assert_allclose(q@net.Y,np.tanh((f@w)[...,2]),atol=1e-13)


class Decisions(unittest.TestCase):
    def test_same_answer_identity(self):
        grid = np.array([r for r in product(range(5),repeat=4) if sum(r)==4])/4
        outer = net.product(grid)
        for fixed in (1,-1):
            y = np.full(len(grid),fixed)
            np.testing.assert_array_equal(net.decode(outer,y,y,y),net.decode(grid,y,y,y))

    def test_product_can_change_final(self):
        q = np.array([[.38,.21,.03,.38]])
        self.assertNotEqual(np.sign((q@net.Y)[0]),np.sign((net.product(q)@net.Y)[0]))

    def test_fallback(self):
        q = np.full((2,4),.25)
        p = np.array([1,-1])
        np.testing.assert_array_equal(net.decode(q,-p,p),[[-1,1],[-1,-1]])

    def test_two_vote_jump(self):
        one = np.ones(1,int)
        path = np.array([[1,1]])
        v = joint_delta(path,-path,one,one,one.astype(bool))
        self.assertEqual(v["net"],1)
        self.assertEqual(v["ranges"]["1"],[-1,1])
        self.assertEqual(v["ranges"]["nonstrict_only"],[1,1])

    def test_all_cells(self):
        paths = np.array(list(product([-1,1],repeat=2)))
        v = components(paths,np.ones(4),np.ones(4))
        self.assertEqual([v[k] for k in ("both","cancel","wrong_id","wrong_action")],[1]*4)

    def test_opposite_action_must_exist(self):
        ones = np.ones(2,int)
        d = dict(a=np.array([[-1,-1,-1],[1,-1,-1]]),h=-np.ones((2,3),int),pose=ones,
                 strict=ones.astype(bool),ref=ones,y=ones,noun=np.array(["a","b"]))
        rows = supplied(d)["common"]
        self.assertEqual((rows["switch"]["both"],rows["backsolve"]["both"]),(1,2))

    def test_one_pair_is_not_full_coverage(self):
        with self.assertRaisesRegex(ValueError,"all transfers"):
            inputs([],[],[],None,None)

    def test_schedules_cost(self):
        d = dict(a=np.ones((2,2)),d=np.ones((2,2)),p=np.array([1,-1]),
                 start=np.array([[0,0],[1,1]]),ta=np.array([[12,13],[18,19]]),
                 td=np.array([[22,23],[28,29]]),extra=np.array([2,70]),fallback=np.zeros(4))
        pred,cost = predict(d,{name:np.zeros(6) for name in net.NAMES})
        self.assertEqual((cost["logical"],cost["tokens"][0],cost["A_tokens"]),(6,152,132))
        np.testing.assert_array_equal(pred["R"],pred["P"])


if __name__=="__main__":
    unittest.main()
