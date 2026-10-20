"""Test new observation isolation, partial geometry and same-source views.

Usage: unittest discovery. Uses synthetic tool outputs only, not real accuracy.
"""
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from mirrorframe.visual_assistance import render, geometry
from mirrorframe.visual_prep_data import freeze_queue

class VisualAssistanceTests(unittest.TestCase):
    def record(self):
        return dict(version='visual_assistance_v1',is_gold=False,status='ok',failure_kind=None,
            observations=dict(target_box=[5,5,12,12],subject_box=[2,2,35,35],anonymous_anchors=[[10,10],[20,10]]),
            dense_points=[dict(index=i,position=p,available=p is not None) for i,p in [(5,[10,10]),(6,[20,10]),(7,[9,20]),(8,None)]],edges=[[5,6],[5,7]])

    def test_views_share_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            rows={v:render(Image.new('RGB',(40,40)),self.record(),v,Path(d)/(v+'.png')) for v in ['T','VT','V2','V3','V4']}
            self.assertEqual(rows['T']['coordinates'],rows['VT']['coordinates'])
            self.assertEqual(rows['V2']['point_positions'],rows['VT']['point_positions'])
            self.assertEqual(rows['V3']['point_positions'],rows['V4']['point_positions'])
            self.assertTrue(all(p in rows['V3']['point_positions'] for p in rows['V2']['point_positions']))
            self.assertEqual(len(rows['V3']['point_positions']),3)
            self.assertEqual(rows['V3']['edges'],[])
            self.assertEqual(len(rows['V4']['edges']),2)

    def test_failure_keeps_original(self):
        with tempfile.TemporaryDirectory() as d:
            r=self.record();r.update(status='unavailable',failure_kind='pose_missing',observations={})
            im=Image.new('RGB',(40,40),'red')
            for v in ['T','V1','V2','V3','V4','VT']:
                out=Path(d)/(v+'.png');meta=render(im,r,v,out)
                self.assertTrue(meta['fallback']);self.assertEqual(meta['coordinates'],'')
                with Image.open(out) as loaded:self.assertEqual(loaded.tobytes(),im.tobytes())

    def test_reject_gold(self):
        r=self.record();r['is_gold']=True
        with self.assertRaises(ValueError):geometry(r)

    def test_component_failures_remain_distinct(self):
        from unittest.mock import patch
        from mirrorframe.visual_assistance import DenseLocator
        from mirrorframe.query_repair_v3 import AutomaticLocatorV3
        obj=object.__new__(DenseLocator);original=lambda *a,**k:None;obj.pose=original
        for query,calls,expected in [('unavailable',[],'query_unavailable'),('ok',[],'detection_failed'),('ok',[{'tool':'pose_anchors'}],'pose_missing')]:
            raw=dict(status='unavailable',query_trace={'status':query},calls=calls,is_gold=False)
            with patch.object(AutomaticLocatorV3,'__call__',return_value=raw):
                result=obj(Image.new('RGB',(40,40)),'single question')
            self.assertEqual(result['failure_kind'],expected)
            self.assertEqual(result['dense_points'],[])
            self.assertIs(obj.pose,original)
        with patch.object(AutomaticLocatorV3,'__call__',side_effect=RuntimeError('backend failed')):
            with self.assertRaises(RuntimeError):obj(Image.new('RGB',(40,40)),'single question')
        self.assertIs(obj.pose,original)

    def test_render_failure_records_real_fallback(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            im=Image.new('RGB',(40,40),'purple');out=Path(d)/'fallback.png'
            with patch('mirrorframe.visual_assistance.ImageDraw.Draw',side_effect=OSError('synthetic draw failure')):
                result=render(im,self.record(),'V4',out)
            self.assertEqual(result['failure_kind'],'render_failed')
            self.assertTrue(result['fallback']);self.assertEqual(result['point_positions'],[])
            with Image.open(out) as loaded:self.assertEqual(loaded.tobytes(),im.tobytes())

    def test_queue_does_not_cross_split_or_use_answers(self):
        pool=[dict(sample_id=str(i),source_group=str(i),sha256=str(i),part='human_upper_limb',split='train' if i<4 else 'val') for i in range(8)]
        accepted=[dict(pair_id='0',source_group='0',sha256='0')]
        queue,first,excluded=freeze_queue(pool,accepted,[dict(a='1',b='5')])
        self.assertEqual({r['sample_id'] for r in queue},{'2','3','4','6','7'})
        self.assertTrue(all(r['destination']==('train' if r['split']=='train' else 'internal_eval') for r in first))
        self.assertEqual(queue,freeze_queue(pool,accepted,[dict(a='1',b='5')])[0])

    def test_answer_schema_matches_smoke_prompt(self):
        from mirrorframe.visual_prep_smoke import answer_prompt
        from mirrorframe.input_variants import parse
        self.assertIn('仅含semantic_answer',answer_prompt('问题'))
        self.assertEqual(parse('{"semantic_answer":"left"}','C0'),('left',None))
        self.assertIsNotNone(parse('{"semantic_answer":"left","state":{}}','C0')[1])

    def test_dense_retention_does_not_change_v3_selection(self):
        import numpy as np
        from mirrorframe.visual_assistance import DenseLocator
        from mirrorframe.query_repair_v3 import AutomaticLocatorV3
        def configure(cls):
            obj=object.__new__(cls)
            obj.detect=lambda image,text:[dict(box=[1,1,30,30],score=.9,label='person')]
            points=np.ones((1,133,2))*10;scores=np.ones((1,133))*.9
            points[0,6]=[20,10];scores[0,8]=.1
            obj.pose=lambda *a,**k:(points,scores)
            return obj
        im=Image.new('RGB',(40,40));q='男子的举起的手属于其自身的左侧还是右侧？'
        old=configure(AutomaticLocatorV3)(im,q);new=configure(DenseLocator)(im,q)
        self.assertEqual(old['status'],'ok');self.assertEqual(old['observations'],new['observations'])
        self.assertEqual(old['selected_owner'],new['selected_owner']);self.assertEqual(old['selected_target'],new['selected_target'])
        self.assertEqual(len(new['dense_points']),12)
        self.assertFalse(next(p for p in new['dense_points'] if p['index']==8)['available'])
        self.assertEqual(len(new['raw_pose']['points'][0]),133)
