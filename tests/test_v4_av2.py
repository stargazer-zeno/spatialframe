"""Synthetic checks for AV2 geometry, public-only inference and paired accounting.

Run unittest discovery with PYTHONPATH=src:scripts. No photos or labels needed.
"""
import io
import math
import random
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
from PIL import Image

from mirrorframe.av2_input_v4 import parse, predict, rings, assign, right_score, solve
from v4_av2_frames import interpolate, nearby, aligned
from v4_av2_packet import marked, questions
from v4_av2_project import rot, eligible_triple
from v4_av2_verify import compare, summarize


def car(x,y,stamp=0):
    return dict(tx_m=x,ty_m=y,tz_m=0.,qw=1.,qx=0.,qy=0.,qz=0.,track_uuid=str(y),
                width_m=1.5,height_m=1.6,length_m=4.,timestamp_ns=stamp)


class AV2Geometry(unittest.TestCase):
    def test_rotation_convention(self):
        a=math.sqrt(.5)
        R=rot([a,0,0,a])
        np.testing.assert_allclose(R[:,0],[0,1,0],atol=1e-8)
        np.testing.assert_allclose(R[:,1],[-1,0,0],atol=1e-8)
        with self.assertRaises(ValueError):
            rot([0,0,0,0])

    def test_interpolate_sign_and_missing_neighbor(self):
        v=car(10,0)
        w=dict(car(12,0,100_000_000),qw=-1.)
        t=pa.Table.from_pylist([v,w])
        p=interpolate(t,v,25_000_000)
        self.assertEqual(p['tx_m'],10.5)
        self.assertEqual(p['qw'],1.)
        self.assertIsNone(interpolate(t,v,-1))
        self.assertIsNone(interpolate(t,w,500_000_000))

    def test_projection_and_physical_left(self):
        # Camera axes in ego coordinates are right, down and forward.
        extr=dict(sensor_name='camera',tx_m=0.,ty_m=0.,tz_m=0.,qw=.5,qx=-.5,qy=.5,qz=-.5)
        k=dict(sensor_name='camera',fx_px=800.,fy_px=800.,cx_px=500.,cy_px=400.)
        vehicles=[car(20,y) for y in (0,5,-5)]
        c=dict(size=[1000,800],camera='camera',vehicles=vehicles,uv=[[500,400],[300,400],[700,400]])
        tables={'annotations':vehicles,'calibration/intrinsics':[k],'calibration/egovehicle_SE3_sensor':[extr]}
        with patch('v4_av2_frames.table',side_effect=lambda z,name:pa.Table.from_pylist(tables[name])):
            r=aligned(None,c,0)
            self.assertEqual(r['lateral'],[5.,-5.])
            np.testing.assert_allclose(r['uv'],c['uv'])
            np.testing.assert_allclose(r['camera_forward'],[0.,0.,1.])

    def test_spacing(self):
        def log(x,t,city='PIT'):
            return dict(city=city,candidate=dict(city_xy=[x,0],stamp=t*10**9))
        self.assertTrue(nearby(log(0,0),log(75,10)))
        self.assertTrue(nearby(log(0,0),log(29,400)))
        self.assertFalse(nearby(log(0,0),log(40,26)))
        self.assertFalse(nearby(log(0,0),log(0,0,'MIA')))

    def test_occlusion_screen(self):
        uv=np.array([[100,100],[300,100],[500,100]])
        box=np.hstack([uv-50,uv+50])
        xyz=np.array([[10.,y,0.] for y in (-4,0,4)])
        def check():
            return eligible_triple(box,uv,np.array([10,12,11]),np.full(3,30),xyz,
                                   np.tile([0,1,0],(3,1)),np.arange(3),650,False)
        self.assertIsNotNone(check())
        box[0,2]=320
        self.assertIsNone(check())


class AV2Language(unittest.TestCase):
    def setUp(self):
        self.names=['red','blue','green']
        self.centers=[[160,100],[70,100],[260,100]]
        self.row=dict(aligned=dict(uv=self.centers,lateral=[4,-4],
                                   vehicles=[car(10,y) for y in (0,4,-4)]))
        self.obs=dict(rings=dict(zip(self.names,self.centers)),size=[320,200],yaw=math.pi,
                      dets=[dict(box=[x-35,y-40,x+35,y+40],score=.9) for x,y in self.centers],
                      match={name:i for i,name in enumerate(self.names)})

    def test_marks(self):
        buf=io.BytesIO()
        Image.new('RGB',(320,200)).save(buf,'PNG')
        data=marked(buf.getvalue(),self.centers,self.names)
        pixels=np.asarray(Image.open(io.BytesIO(data)))
        self.assertEqual(rings(pixels),self.obs['rings'])
        self.assertIsNone(rings(np.zeros_like(pixels)))
        self.assertEqual(assign([70,100],self.obs['dets']),1)
        self.assertIsNone(assign([0,30],self.obs['dets']))

    def test_parse_all_counterfactuals_and_option_order(self):
        for slot in range(8):
            sample=list(questions(self.row,self.names,'sha',slot,random.Random(slot)))
            for r,t in sample:
                q=parse(r['question'])
                self.assertEqual((q.viewer,q.target,q.body),(t['viewer'],t['target'],t['body']))
                answers=solve(q,self.obs,['right','left'])
                self.assertEqual(answers['pred']['ray_height'],1-t['answer'])
            self.assertEqual(sample[0][1]['answer'],sample[1][1]['answer'])
            self.assertNotEqual(sample[0][1]['answer'],sample[2][1]['answer'])
            self.assertEqual(sample[0][1]['answer'],sample[-1][1]['answer'])
        self.assertIsNone(parse('blue and red and green in the image'))
        with self.assertRaises(TypeError):
            predict(pixels=None,question='x',options=[],observe=None,benchmark='AV2')

    def test_heading_sign(self):
        self.assertLess(right_score([0,1],[2,1],0),0)
        self.assertGreater(right_score([0,1],[2,1],math.pi),0)
        self.assertGreater(right_score([0,1],[0,2],math.pi/2),0)

    def test_missing_and_duplicate(self):
        q=parse('In the image red then green')
        self.assertEqual(solve(q,self.obs,['left','right'])['mode'],'screen')
        q=parse('Facing the front red then green')
        self.obs['match']['green']=0
        self.assertEqual(solve(q,self.obs,['left','right'])['mode'],'heading_only')
        self.obs['match']['red']=None
        self.assertEqual(solve(q,self.obs,['left','right'])['mode'],'no_viewer')

    def test_unanswered_and_cluster_size(self):
        rows=list(questions(self.row,self.names,'sha',0,random.Random(0)))
        pred={r['id']:solve(parse(r['question']),self.obs,r['options']) for r,t in rows}
        pred[rows[1][0]['id']]=None
        s=summarize([t for r,t in rows],pred,{'sha':True})
        self.assertEqual(s['methods']['screen']['slices']['overlap_pair'],[0,1])
        self.assertEqual(s['ray_height_vs']['heading']['n'],1)
        self.assertEqual(compare([1,0,1],[0,1,1])['discordance'],2/3)


class SiteTests(unittest.TestCase):
    def test_transitive_geography_and_intervals(self):
        from v4_av2_sites import components
        def point(x,time,city='WDC'):
            return dict(city=city,xy=[x,0],first=time,last=time+10)
        rows=dict(a=point(0,0),b=point(70,30),c=point(150,60),d=point(490,65),e=point(75,66,'MIA'))
        self.assertEqual(len(set(components(rows,100).values())),3)
        self.assertEqual(len(set(components(rows,100,True).values())),2)

    def test_bootstrap_whole_sites(self):
        from v4_av2_verify import cluster_ci,locate
        self.assertEqual(cluster_ci([1,-1],['a','a']),[0.,0.])
        self.assertEqual(cluster_ci([1,-1],['a','b']),[-1.,1.])
        boxes=[[10,10,30,30],[20,20,40,40]]
        self.assertTrue(locate(boxes[1],boxes,1))
        self.assertFalse(locate(boxes[1],boxes,0))
        self.assertFalse(locate([0,0,1,1],boxes,0))
