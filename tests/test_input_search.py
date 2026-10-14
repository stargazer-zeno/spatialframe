"""Test finite candidate input isolation, schema scoring and guarded selection.

Usage: unittest discovery. Synthetic geometry and predictions exercise leakage,
real-tool fallback, context crops and side-specific guards without GPU inference.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from mirrorframe.input_variants import request,observations,render_views,parse
from mirrorframe.input_search import choose,selection_metrics


class InputSearchTests(unittest.TestCase):
    def item(self):
        return dict(question='穿外套的人的手属于其自身的左侧还是右侧？',image='original.png',
            review_observations=dict(target_box=[1,2,3,4],subject_box=[0,0,10,10],anonymous_anchors=[[2,3],[7,3]]),
            review_image='review.png',review_crop='crop.png',review_crop_metadata={'crop_box_original':[0,0,12,12]})

    def test_label_and_identity_do_not_enter_requests(self):
        item=self.item();item.update(semantic_answer='SECRET_GOLD',body_identity='SECRET_ID',pair_question='SECRET_PAIR')
        for group in ('C0','F0','CR','FR','NR','ZR','HR','SR'):
            payload=request(item,group)
            self.assertNotIn('SECRET_',payload['prompt'])
            self.assertNotIn('review.png',payload['prompt'])
        self.assertIn('target_box',request(item,'NR')['prompt'])
        self.assertNotIn('[1, 2, 3, 4]',request(item,'SR')['prompt'])

    def test_automatic_never_uses_reviewed_fallback(self):
        tool=dict(status='unavailable',observations={})
        for group in ('CT','FT','NT','ZT','HT','ST'):
            payload=request(self.item(),group,tool)
            self.assertEqual(payload['image'],'original.png');self.assertFalse(payload['has_observations'])
            self.assertNotIn('[1, 2, 3, 4]',payload['prompt'])
        with self.assertRaises(ValueError):request(self.item(),'CT')

    def test_anonymous_knee_geometry(self):
        row=dict(question='人的戴护膝的膝盖属于其自身的左侧还是右侧？',target_box=[1,2,3,4],owner_box=[0,0,10,10],
                 keypoints={'left_hip':[7,3],'right_hip':[2,3]},body_identity='SECRET')
        obs=observations(row)
        self.assertEqual(obs['anonymous_anchors'],[[2,3],[7,3]])
        self.assertNotIn('body_identity',obs)

    def test_crop_preserves_owner_and_target(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);Image.new('RGB',(100,100),'white').save(root/'source.png')
            obs=dict(target_box=[5,40,15,50],subject_box=[20,20,70,80],anonymous_anchors=[[25,30],[50,30]])
            meta=render_views(root/'source.png',obs,root/'overlay.png',root/'crop.png')
            x1,y1,x2,y2=meta['crop_box_original']
            self.assertLessEqual(x1,5);self.assertLessEqual(y1,20);self.assertGreaterEqual(x2,70);self.assertGreaterEqual(y2,80)
            with Image.open(root/'crop.png') as im:self.assertEqual(im.size,(x2-x1,y2-y1))

    def test_state_schema_and_strict_output(self):
        state=dict(frame='body',target_box=[1,2,3,4],owner_box=[0,0,10,10],body_identity='right')
        text=json.dumps(dict(state=state,semantic_answer='left'))
        self.assertEqual(parse(text,'SR'),('left',None))
        self.assertIsNone(parse(text,'CR')[0])
        self.assertIsNone(parse('```json\n'+text+'\n```','SR')[0])
        self.assertIsNone(parse('{"state":{},"semantic_answer":"left","semantic_answer":"right"}','ST')[0])

    def test_guard_rejects_high_score_with_side_regression(self):
        def m(pairs,right,tokens=100):return dict(pair_correct=pairs,total_correct=pairs*2,macro_recall=.7,generated_tokens=tokens,recalls={'body_left':.6,'body_right':right})
        metrics={'CR':m(10,.9),'FR':m(20,.6),'HR':m(15,.85),'NR':m(15,.85,90)}
        winner,eligible=choose(metrics,list(metrics),'CR',.05)
        self.assertEqual(winner,'NR');self.assertNotIn('FR',eligible)

    def test_selection_rejects_missing_predictions(self):
        gold=[dict(sample_id='a',pair_id='p',frame='body',semantic_answer='left')]
        with self.assertRaises(ValueError):selection_metrics(gold,[])


if __name__=='__main__':unittest.main()
