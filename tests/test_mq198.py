"""Synthetic MQ198 scoring checks. Run unittest discovery with test_mq198.py."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq198_score import groups, failures
from mq198_stats import totals, compared, cases, geometry


class TestCounts(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[1,-1],[-1,1],[1,1],[-1,-1]])
        self.z = np.array([[0,-1],[1,-1],[1,1],[-1,0]])
        self.b = np.array([[1,-1],[-1,1],[0,0],[-1,0]])
        self.ids = np.array([0,0,0,1])

    def test_views(self):
        t = totals(self.z,self.y)
        self.assertEqual([t[k] for k in ("views","both","one","zero","double_wrong")],[4,1,2,1,1])
        self.assertEqual(t["ends"],[2,2])

    def test_incomplete(self):
        t = totals(self.b,self.y)
        self.assertEqual((t["missing"],t["incomplete"]),(3,2))

    def test_comparison(self):
        t = compared(self.z,self.b,self.y,self.ids)
        self.assertEqual([t[k] for k in ("gain","loss","common","loss_common")],[1,2,1,1])
        self.assertAlmostEqual(t["macro_pp"],-100/6)
        self.assertEqual(t["win_tie_loss"],[0,1,1])

    def test_null(self):
        z = np.repeat(self.z[...,None],3,axis=2)
        y = np.repeat(self.y[...,None],3,axis=2)
        t = cases(z,z,y,self.ids,self.ids==5)
        self.assertEqual(t["heads"]["C"]["both"],0)
        self.assertIsNone(t["L_C"]["macro_pp"])

    def test_threshold(self):
        q = np.stack((self.y,np.ones_like(self.y)),2)*100.
        q[0,1,1] = 99.9999
        t = groups(q)
        self.assertEqual([v.tolist() for v in t.values()],[
            [False,True,False,False],[False,False,True,True],[True,False,False,False]])

    def test_failure_list(self):
        roster = [dict(clip=i,time=i,frame=0,subject=0) for i in range(4)]
        z,b,y = [np.repeat(u[...,None],3,axis=2) for u in (self.z,self.b,self.y)]
        a = failures(z,b,y,np.ones(8),roster,[{}]*8)
        self.assertEqual([v["time"] for v in a],[0,1,3])
        self.assertEqual([v["lost"] for v in a],[True,True,False])

    def test_missing_pair(self):
        uv = np.arange(16).reshape(1,8,2)
        a = dict(uv=uv[:,None,np.arange(8)^1],joint_ok=np.ones((1,1,8),bool),
                 good=np.zeros((1,1),bool))
        a["joint_ok"][0,0,2] = False
        s = geometry(a,0,uv,np.ones(1,bool))
        self.assertEqual(s["swaps"]["swap_closer"],[1,0,1,1])
        self.assertEqual(s["rel"]["n"],7)
        self.assertEqual(s["usable"],0)


if __name__=="__main__":
    unittest.main()
