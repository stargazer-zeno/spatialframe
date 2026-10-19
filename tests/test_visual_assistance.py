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

    def test_queue_does_not_cross_split_or_use_answers(self):
        pool=[dict(sample_id=str(i),source_group=str(i),sha256=str(i),part='human_upper_limb',split='train' if i<4 else 'val') for i in range(8)]
        accepted=[dict(pair_id='0',source_group='0',sha256='0')]
        queue,first,excluded=freeze_queue(pool,accepted,[dict(a='1',b='5')])
        self.assertEqual({r['sample_id'] for r in queue},{'2','3','4','6','7'})
        self.assertTrue(all(r['destination']==('train' if r['split']=='train' else 'internal_eval') for r in first))
        self.assertEqual(queue,freeze_queue(pool,accepted,[dict(a='1',b='5')])[0])
