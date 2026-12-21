"""Synthetic verification tests. Run unittest discovery with PYTHONPATH=src:scripts.

Check hypothesis signs, observation budgets, no look-ahead and paired accounting.
"""
import math
import unittest

import numpy as np

from mirrorframe.av2_input_v4 import CarQuery
from mirrorframe.verification_v4 import (binary_channel, gain, hypotheses, iou,
    norm, projection, visual_evidence)
from v4_s2_replay import decide,conditional
from v4_s2_av import counterfactual,fault_gain,plan
from v4_s2_report import paired
from v4_s2_probes import align_boxes


def point(x,z=0):
    return dict(p=[x,0,z],sigma_p=[.1,.1,.1],fusion=dict(mu_fuse=0.,sigma_theta=.1),
                box=[20*x,0,20*x+10,10],oa=dict(p_oa=[.7]+[0]*179+[.3]+[0]*179))


class HypothesisTests(unittest.TestCase):
    def setUp(self):
        self.obj={str(j):point(j) for j in range(-4,5)}
        self.pairs=[[0,j,int(j<0),.7] for j in [1,-1,2,-2,3,-3,4,-4]]
        self.p=hypotheses(self.pairs,self.obj,'REL_LR')
        self.r=dict(objects=self.obj,pairs=self.pairs)

    def test_axes(self):
        for relation,b in [('REL_LR',point(2)),('REL_VIS',point(0,-2))]:
            answer,conf=projection(point(0),b,relation,0.)
            self.assertEqual(answer,0)
            self.assertGreater(conf,.99)
            self.assertEqual(projection(point(0),b,relation,math.pi)[0],1)
        self.assertAlmostEqual(iou([0,0,2,2],[1,0,3,2]),1/3)

    def test_support_budget_and_missing(self):
        self.assertEqual(len(self.p.weights),8)
        self.assertAlmostEqual(self.p.weights.sum(),1.)
        self.assertIsNone(hypotheses([],{},'REL_VIS'))
        self.assertEqual(decide(None,None,[],{}),(-1,None))
        with self.assertRaises(ValueError):
            decide(self.r,self.p,['joint','mirror','joint'],{})

    def test_gain_depends_on_answer_not_identity(self):
        c=binary_channel([0,1],1.)
        self.assertAlmostEqual(gain([.5,.5],[0.,1.],c),1.)
        self.assertAlmostEqual(gain([.5,.5],[.6,.6],c),0.)
        with self.assertRaises(ValueError):
            gain([.5,.5],[0,1],np.ones((2,2)))
        self.assertAlmostEqual(self.p.information()['mirror'],0.)
        self.assertGreater(self.p.information()['joint'],0.)

    def test_conditional_and_alignment(self):
        evidence=np.array([1.,0.,0.,0.])
        self.assertGreater(self.p.information([('joint',evidence)])['mirror'],0.)
        self.assertEqual(self.p.decide([('joint',evidence)])[0],0)
        self.assertEqual(self.p.decide([('joint',[0,1,0,0])])[0],1)
        calls=[]
        class Guard:
            def __getitem__(self,k):
                calls.append(k)
                if k!='joint':
                    raise AssertionError('look-ahead')
                return [[dict(box=point(0)['box'],score=.9)],[dict(box=point(-1)['box'],score=.9)]]
        self.assertEqual(decide(self.r,self.p,['joint'],Guard())[0],1)
        self.assertEqual(calls,['joint'])
        self.assertEqual(decide(self.r,self.p,[],Guard())[0],0)
        self.assertEqual(calls,['joint'])

    def test_sequential_policy_does_not_see_unselected_actions(self):
        from unittest.mock import patch
        first=dict(joint={0})
        class Guard:
            def __getitem__(self,key):
                if key!=0:
                    raise AssertionError('read unselected question')
                return dict(joint=[[],[]])
        with patch('v4_s2_replay.BUDGET',1):
            c=conditional([self.r]*2,[self.p]*2,dict(mirror=[0,1]),dict(info=first),Guard(),'joint')
        self.assertEqual(c['joint'],{0})
        self.assertEqual(len(c['mirror']),1)

    def test_mirror_preserves_front_and_back(self):
        self.obj['0']['fusion']['mu_fuse']=math.pi/2
        p=[0.]*360
        p[270]=1.
        np.testing.assert_allclose(visual_evidence('mirror',dict(p_oa=p),self.pairs,self.obj),[1.,0.])
        p[270],p[90]=0.,1.
        np.testing.assert_allclose(visual_evidence('mirror',dict(p_oa=p),self.pairs,self.obj),[0.,1.])
        with self.assertRaises(ValueError):
            norm([0.,0.])


class VehicleProbeTests(unittest.TestCase):
    def test_quota_and_mutual_exclusion(self):
        rows=[{k:dict(info=i,margin=-i,risk=1) for k in ['viewer','target','mirror']} for i in range(20)]
        for schedule in plan(rows,5).values():
            for key in ['viewer','target','mirror']:
                self.assertEqual(sum(key in v for v in schedule),5)
            for steps in schedule:
                self.assertLessEqual(len(steps),2)
                self.assertFalse('viewer' in steps and 'mirror' in steps)
        self.assertGreater(fault_gain([.4,0.,0.])[0],0.)
        self.assertAlmostEqual(fault_gain([.5,.5,0.])[0],0.)

    def test_crop_coordinates(self):
        got=align_boxes([[0,10,100,120],[120,0,170,50]],[.7,.8],300,100,400,210)
        self.assertEqual(got,[dict(box=[300,110,400,210],score=.7)])

    def test_new_heading_and_box_used_together(self):
        q=CarQuery('red','blue',True)
        image=dict(rings={'red':[50,80],'blue':[150,80]},size=[200,150],match={'red':None,'blue':0},
                   yaw=None,dets=[dict(box=[110,40,190,120])])
        local={'red':dict(best=0,oa=dict(azimuth_deg=0),dets=[dict(box=[10,40,90,120])],
                          detect_sec=2.,oa_sec=.5)}
        before=counterfactual(q,image,['left','right'],[],{})
        after=counterfactual(q,image,['left','right'],['viewer'],dict(local=local))
        self.assertEqual((before['y'],after['y']),(1,0))
        self.assertEqual((after['mode'],after['oa'],after['det']),('both',1,1))
        self.assertIsNone(image['match']['red'])
        with self.assertRaises(ValueError):
            counterfactual(q,image,['left','right'],['viewer','mirror'],{})

    def test_cluster_bootstrap(self):
        result=paired([1,0],[0,1],['A','A'])
        self.assertEqual(result['ci'],[0.,0.])
        self.assertEqual((result['gain'],result['harm']),(1,1))


class UpperBoundTests(unittest.TestCase):
    def test_whole_sources_and_incremental_reach(self):
        from v4_s2_ceiling import whole,ceiling
        hits={'none':np.array([True,False,False,False]),
              'joint':np.array([False,True,False,False]),
              'mirror':np.array([False,False,False,False]),
              'all':np.array([False,False,True,False])}
        u=ceiling(hits)
        self.assertEqual(u['available_once'].sum(),2)
        self.assertEqual(u['available_twice'].sum(),3)
        self.assertEqual(u['second_only'].sum(),1)
        self.assertEqual(u['vulnerable'].sum(),1)
        np.testing.assert_array_equal(whole(u['available_twice'],['a','a','b','b']),[True,False])
