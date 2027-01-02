"""Check CPU projections, per-camera residuals and changes in correctness."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq197_score import components, group, same
from mq197_check import recompute, METHODS


class Scores(unittest.TestCase):
    def test_adjusted_gradient(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(10,3,4))
        y = rng.normal(size=(10,3,3))
        back = rng.normal(size=(10,3,3,3))
        y[0] = 0
        theta = rng.normal(size=(5,3))
        idx = np.stack([rng.permutation(10) for _ in range(3)],1)
        for k in METHODS:
            fun = lambda t: recompute(x,y,t,back,k,idx if k=="T" else None)
            _,g = fun(theta)
            for i,h in enumerate(np.eye(15).reshape(15,5,3)*1e-5):
                self.assertAlmostEqual(g.ravel()[i],(fun(theta+h)[0]-fun(theta-h)[0])/2e-5)

    def test_amplitude(self):
        y = np.array([[10.,-20.],[20.,-1.]])
        z = np.array([[2.,1.],[10.,17.]])
        r = components(y,z)
        self.assertEqual(r["suppressed_reverse"],1)
        self.assertEqual(r["relation_match"],0)
        self.assertAlmostEqual(r["common_rmse"],np.sqrt((6.5**2+4**2)/2))
        self.assertAlmostEqual(r["difference_rmse"],np.sqrt((14.5**2+14**2)/2))

    def test_order_can_reverse_with_wrong_identity(self):
        y = np.array([[1.,-1.],[-1.,1.]])
        r = components(y,-y)
        same([r["relation_match"],r["match_both_wrong"],r["predicted_reverse"]],[2,2,2])

    def test_rejected_is_not_reversed(self):
        y = np.array([[1.,1.],[1.,-1.]])
        r = components(y,np.array([[0.,1.],[2.,1e-8]]))
        same([r["relation_match"],r["suppressed_reverse"]],[0,0])

    def test_shift_control(self):
        rng = np.random.default_rng(993)
        x = rng.normal(size=(8,3,4))
        y = rng.normal(size=(8,3,3))
        a = np.broadcast_to(np.eye(3),(8,3,3,3))
        t = rng.normal(size=(5,3))
        idx = np.stack([rng.permutation(8) for _ in range(3)],1)
        f,g = recompute(x,y,t,a,"T",idx)
        b,h = recompute(x[idx,np.arange(3)],y[idx,np.arange(3)],t,a,"V")
        self.assertAlmostEqual(f,b)
        np.testing.assert_allclose(g,h,atol=1e-11)

    def test_person_macro(self):
        y = np.array([[1,-1]]*4)
        p = np.repeat(y[:,:,None],5,2)
        p[0,0,0] = -1
        p[1:3,1,1] = 1
        out = group(y,p,np.array([0,1,1,1]),np.arange(4),y,p)
        r = out["changes"]["V-C"]
        self.assertAlmostEqual(r["macro_pp"],100/6)
        self.assertAlmostEqual(r["pooled_pp"],-25.)
        same([r["fixed"],r["harmed"]],[1,2])
        same(r["transitions"],[[0,0,0],[0,0,1],[0,2,1]])
        self.assertEqual(len(out["changes"]),7)
