"""Check the MQ189 detector, missing channels, assignment and paired estimates via unittest."""
import sys
from pathlib import Path
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from mq189_capture import route, same
from mq189_measure import points, selected, channels, sample
from mq189_lock import decisions, consistency, crossed
from mq189_stats import assignment, swaps, iou, totals, effect


def person(x,w,score=.8):
    return dict(box=[x,0,x+w,100],score=score,label="person")


class Capture(unittest.TestCase):
    def test_largest_does_not_use_score_order(self):
        r = route([person(5,10,.9),person(120,50),person(120,50,.72)])
        self.assertEqual(r["choices"],dict(frame=[0,"frame"],largest=[2,"proposal"]))
        self.assertEqual(len(r["boxes"]),3)

    def test_rejections(self):
        for d,reason in (([],"no_person"),([person(0,50),person(60,50)],"tie"),
                         ([person(40*i,20) for i in range(9)],"person_overflow")):
            r = route(d)
            self.assertEqual(r["choices"]["largest"],[None,reason])
            self.assertFalse(selected([r],"largest")[1].any())

    def test_cutoff_and_order(self):
        p = np.ones((133,3))
        p[:,0] = np.arange(133)
        p[5,2],p[6,2],p[14,1] = .5,.499,2160
        xy,ok = points(p)
        same(xy[:,0],[5,6,11,12,13,14,15,16])
        same(ok,[1,0,1,1,1,0,1,1])

    def test_assignment_does_not_change_choice(self):
        row = route([person(0,30),person(70,75)])
        row["joints"] = [np.tile([x,20,1],(133,1)) for x in (20,15,90)]
        out = assignment(row,np.tile([15,20],(8,1)))
        self.assertTrue(out["outside"])
        self.assertEqual(out["other_better"],[1])
        self.assertEqual(row["choices"]["largest"][0],2)


class Readout(unittest.TestCase):
    def test_independent_ankles(self):
        same(channels(np.array([0,1,1,1],bool)),[0,1,1,0])
        same(channels(np.array([1,1,0,1],bool)),[0,1,0,1])

    def test_asymmetric_grid_and_out_of_bounds(self):
        import torch
        z = np.arange(1,101,dtype=np.float32).reshape(10,10)
        xy = np.array([[-3,5],[8,2],[1,6],[8,8]])
        result = sample(torch,np.stack([z,z[:,::-1]]),xy,np.array([0,1,1,1],bool))
        same(result["stable"][0],[0,1,-1,0])
        same(result["depth"][0,:,0],0)

    def test_missing_input_masks_intercept(self):
        p = decisions(np.ones((2,8)),np.array([False,True]),np.array([-1,0]))
        same(p[0,:8],0)
        same(p[:,8],[-1,0])

    def test_cross_keeps_inputs_separate(self):
        a = dict(x=np.broadcast_to(np.arange(3)[:,None,None],(3,16,16)),
                 stable=np.broadcast_to(np.array([1,-1,0])[:,None,None,None],(3,16,2,4)),
                 good=np.ones((3,16),bool))
        x,good,s,ankle = crossed(a)
        same(x[:,0,0,0],[0,1,0,1,2,0,2])
        same(ankle[:,0,0],[1,1,-1,-1,1,0,0])
        p = decisions(np.ones((7,2,16,8)),good,ankle)
        consistency(p,good,s)
        p[4,0,0,-1] *= -1
        with self.assertRaises(AssertionError):
            consistency(p,good,s)

    def test_swap_and_missing_pair(self):
        x = np.arange(16).reshape(1,8,2)
        v = np.ones((1,8),bool)
        v[0,2] = False
        r = swaps(x,x[:,np.arange(8)^1],v)
        self.assertEqual(r["swap_closer"],[1,0,1,1])

    def test_intersection(self):
        a = np.array([[0,4,0,4]]*3)
        b = np.array([[0,4,0,4],[1,3,1,3],[0,4,4,8]])
        same(iou(a,b),[1,.25,0])

    def test_denominators(self):
        p = np.array([[1,1],[0,1],[1,-1],[1,1]])
        r = totals(p,np.ones_like(p))
        self.assertEqual(r["both"],[1,1])
        self.assertEqual(r["common_hit"],[1,0])
        self.assertEqual(r["common_C"],[1,1])

    def test_interaction(self):
        p = np.ones((4,4,1),int)
        p[1,1,0] = 0
        p[2,0,0] = -1
        v = effect(p,np.ones((4,1),int),True)
        self.assertEqual(v["interaction"],[2])
        self.assertEqual(v["common_all"],[1])
        self.assertEqual(v["PG_to_PP"]["gain"],[1])
