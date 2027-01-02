"""Counterexamples to consistency as a metric and checks of MQ180 contrasts.

python -B -m unittest discover -s tests -p 'test_mq180_stats.py' -v
"""
import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq180_stats import endpoints, paired, uncertainty, summary, selections


class Pairs(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([[[1,1],[-1,1]],[[-1,-1],[1,-1]],[[1,-1],[-1,-1]]])

    def test_constant(self):
        _,_,s = endpoints(np.ones_like(self.ref),self.ref)
        self.assertEqual((s["joint"],s["relation"]),(0,[0,3]))

    def test_copy_body(self):
        p = self.ref.copy()
        p[:,:,0] = p[:,:,1]
        _,_,s = endpoints(p,self.ref)
        self.assertEqual((s["joint"],s["both"]),(0,[0,3]))

    def test_invert(self):
        _,_,s = endpoints(-self.ref,self.ref)
        self.assertEqual((s["joint"],s["relation"],s["both_wrong"]),(0,[3,3],[3,3]))

    def test_swapped_camera(self):
        _,_,s = endpoints(self.ref[:,::-1],self.ref)
        self.assertEqual((s["joint"],s["relation"],s["both_wrong"]),(0,[3,3],[3,0]))

    def test_missing(self):
        p = self.ref.copy()
        p[0,1,0] = 0
        _,_,s = endpoints(p,self.ref)
        self.assertEqual((s["unresolved"],s["joint"],s["both_wrong"]),(1,2,[0,0]))

    def test_invalid_reference(self):
        q = self.ref.copy()
        q[2,1,1] *= -1
        with self.assertRaises(ValueError):
            endpoints(self.ref,q)

    def test_ceiling(self):
        q = self.ref.copy()
        q[0,0,0] *= -1
        q[:2,1,1] *= -1
        b = q.copy()
        b[:2,1,1] *= -1
        ids = np.array([0,1,1])
        z = summary(self.ref,dict(Q=q,B=b,F=b),ids,ids,self.ref[:,:,0]*self.ref[:,:,1],True)
        self.assertEqual(z["methods"]["B"]["B_net_by_C"],[1,1])
        self.assertEqual(z["methods"]["B"]["net"],1)

    def test_unshared_c(self):
        p = self.ref.copy()
        p[2,0,0] *= -1
        ids = np.array([0,1,1])
        with self.assertRaises(AssertionError):
            summary(self.ref,dict(Q=p,B=self.ref,F=p),ids,ids,self.ref[:,:,0]*self.ref[:,:,1],True)

    def test_threshold(self):
        t = np.array([[[100,100],[99,100],[-100,100]],[[80,80],[91,80],[-150,80]]])
        d = {"targets":t}
        a = dict(valid=np.ones((2,3),bool),frame=np.array([0,1]))
        g = {k:int(m.sum()) for k,_,m in selections(d,a)}
        self.assertEqual([g[k] for k in ("all","strong","LR_reverse","any_reverse","LM_same")],
                         [2,1,1,2,0])

    def test_macro(self):
        _,_,v = paired(np.array([1,1,1,-1]),np.array([0,0,0,1]))
        self.assertEqual(v.mean(),0.)

    def test_exact(self):
        z = uncertainty(np.ones(5))
        self.assertEqual((z["p"],z["patterns"],z["leave_pp"]),(.0625,32,[1.,1.]))

    def test_null(self):
        z = uncertainty(np.zeros(13))
        self.assertEqual((z["p"],z["patterns"],z["interval_pp"]),(1.,8192,[0.,0.]))
