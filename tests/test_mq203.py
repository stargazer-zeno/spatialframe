"""Synthetic paired coverage and difference-in-differences checks for MQ203."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq203_stats import contrast,recovery,switch,transition,locations,summarize


class Stats(unittest.TestCase):
    def test_recovery(self):
        z = np.ones((6,65,2),int)
        z[1,:3,1] = 0
        z[4,1,1] = -1
        z[4,2,1] = 0
        s = recovery(z,np.ones((65,2),int))
        self.assertEqual((s["common"],s["restored"],s["restored_correct"],
                          s["restored_wrong"],s["unresolved"]),(62,2,1,1,1))

    def test_transition(self):
        x = np.array([True,True,False,False])
        d = transition(x,np.array([True,False,True,False]))
        self.assertEqual(d,dict(before=2,after=2,gain=1,loss=1))

    def test_changed(self):
        s = switch(*map(np.array,([1,2,0,2],[0,1,2,2],[1,1,0,1],[0,-1,1,1])))
        self.assertEqual([s[k] for k in ("changed","switched","dropped","repaired",
                         "formerly_aligned_now_unknown")],[3,1,1,1,1])

    def test_flags(self):
        d = locations(np.array([1,0,0,-1,1,1]))
        self.assertEqual((d["uncertain_pairs"],d["any_conflict"],d["both"]),(1,1,1))

    def test_interaction(self):
        delta = np.zeros(65,int)
        delta[0] = 1
        d = contrast(delta,-delta)
        self.assertEqual(d["total"],2)
        self.assertEqual(d["person"],[2]+[0]*12)
        self.assertAlmostEqual(d["macro_pp"],200/65)

    def test_answers_without_identity(self):
        a = dict(pred=np.ones((6,130,3),int),valid=np.ones((6,130),bool),ids=np.ones((6,130),int))
        flags = np.ones((6,130),int)
        flags[4,2:6] = -1
        a["pred"][1,:2,1] = 0
        s,_ = summarize(a,flags,np.ones((65,2,3),int),np.repeat(np.arange(13),5))
        self.assertEqual(s["main"]["total"],0)
        self.assertEqual(s["primary_bound"]["total"],-2)
        self.assertEqual(s["interaction"]["B"]["total"],1)
