"""Independent synthetic checks of paired transitions and person weighting."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq193_score import contrast, events, group, same
from mq193_check import recompute


class Paired(unittest.TestCase):
    def test_missing_is_not_explicit_wrong(self):
        y = np.array([[1,-1]]*4)
        p = np.array([[0,1],[1,1],[-1,1],[1,-1]])
        hit,r = events(y,p)
        same(hit,[0,1,0,2])
        same([r["no_answer"],r["both_wrong"],r["both"]],[1,1,1])

    def test_drop_person_weight(self):
        a = np.array([0,2,2,1])
        b = np.array([2,1,1,0])
        r = contrast(a,b,np.array([0,1,1,1]))
        self.assertAlmostEqual(r["macro_pp"],100/6)
        self.assertAlmostEqual(r["pooled_pp"],-25.)
        same(r["transitions"],[[0,0,1],[1,0,0],[0,2,0]])
        same([r["fixed"],r["harmed"]],[1,2])
        np.testing.assert_allclose(r["uncertainty"]["leave_pp"],[-200/3,100])

    def test_one_side_to_both_wrong(self):
        r = contrast(np.ones(4,int),np.zeros(4,int),np.arange(4))
        self.assertEqual(r["macro_pp"],0)
        self.assertEqual(r["transitions"][1][0],4)
        same(r["wins_ties_losses"],[0,4,0])

    def test_invalid_reference(self):
        with self.assertRaises(ValueError):
            events(np.array([[0,1]]),np.array([[1,1]]))

    def test_reversal(self):
        y = np.array([[1,-1],[-1,1]])
        p = np.repeat(y[:,:,None],4,2)
        p[:,1,1] = y[:,0]
        r = group(y,p,np.arange(2),np.arange(2))
        self.assertEqual(r["changes"]["J-I"]["fixed"],2)
        self.assertEqual(r["changes"]["J-T"]["macro_pp"],0)

    def test_cpu_shift_gradient(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(8,3,4))
        y = rng.choice([-1,1],size=(8,3))
        t = rng.normal(size=5)
        idx = np.stack([rng.permutation(8) for _ in range(3)],1)
        _,g = recompute(x,y,t,idx,True)
        a = x[idx,np.arange(3)]
        b = y[idx,np.arange(3)]
        _,direct = recompute(a,b,t,None,True)
        np.testing.assert_allclose(g,direct,atol=1e-14)
        f = lambda t: recompute(x,y,t,idx,True)[0]
        for i,h in enumerate(np.eye(5)*1e-5):
            self.assertAlmostEqual(g[i],(f(t+h)-f(t-h))/2e-5)
