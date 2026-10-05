"""Check automatic-tool input isolation, failure accounting and human acceptance.

Usage: unittest discovery. Inputs synthetic proposals and the accepted export;
outputs assertions without loading detectors, GPUs or changing annotations.
"""
import copy
import json
from pathlib import Path
import unittest

from PIL import Image
from mirrorframe.adjudication import validate_submission, FORM
from mirrorframe.io import read_jsonl
from mirrorframe.paired_diagnostic import DATA
from mirrorframe.fixed_tools import queries, choose, coordinate_answer, AutomaticLocator
from mirrorframe.fixed_tool_diagnostic import prompt
from mirrorframe.fixed_tool_report import calculate


class FixedToolsTests(unittest.TestCase):
    def test_current_question_parser(self):
        q=queries('右侧红衣运动员的握网球拍的手属于其自身的左侧还是右侧？')
        self.assertEqual(q['direction'],'right')
        self.assertEqual(q['anchor_family'],'shoulder')
        self.assertIn('tennis racket',q['target_query'])
        self.assertNotIn('left',q['target_query'])
        self.assertEqual(queries('左侧打电话的男子的向前迈出的鞋中心位于该人物双髋中点的画面左侧还是画面右侧？')['anchor_family'],'hip')

    def test_ambiguous_and_duplicate_proposals(self):
        a=dict(box=[0,0,40,90],score=.8)
        self.assertEqual(choose([a,dict(box=[1,1,41,90],score=.79)],100,100),a)
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            choose([a,dict(box=[60,0,100,90],score=.79)],100,100)
        self.assertEqual(choose([a,dict(box=[60,0,100,90],score=.79)],100,100,'right')['box'][0],60)
        with self.assertRaises(ValueError):
            choose([dict(box=[0,0,float('nan'),90],score=.99)],100,100)

    def test_failed_attempt_counts(self):
        locator=AutomaticLocator.__new__(AutomaticLocator)
        def failed(*args):
            raise RuntimeError('actual backend failure')
        locator.detect=failed
        result=locator(Image.new('RGB',(100,100)),'白衣男子的举起的手属于其自身的左侧还是右侧？')
        self.assertEqual(result['status'],'unavailable')
        self.assertEqual(result['observations'],{})
        self.assertEqual(result['tool_calls'],1)
        self.assertEqual(result['calls'][0]['status'],'error')

    def test_prompts_ignore_gold_and_share_controls(self):
        r=dict(question='女孩的手属于其自身的左侧还是右侧？')
        poisoned=dict(r,semantic_answer='left',body_identity='left',target_box=[1,2,3,4],
                      keypoints={'left_wrist':[99,99]},machine={'gold':'right'},image='answer_right.jpg')
        for g in ('A','V0','VD','C0','CR','CT'):
            self.assertEqual(prompt(r,g),prompt(poisoned,g))
        self.assertEqual(prompt(r,'C0'),prompt(r,'CT'))
        self.assertEqual(prompt(r,'CR'),prompt(r,'CT'))

    def test_calculator_missing_and_boundary(self):
        self.assertEqual(coordinate_answer(dict(status='unavailable')),'unknown')
        r=dict(status='ok',observations=dict(target_box=[0,0,10,10],anonymous_anchors=[[10,5],[20,5]]))
        self.assertEqual(coordinate_answer(r),'left')
        r['observations']['target_box']=[10,0,20,10]
        self.assertEqual(coordinate_answer(r),'unknown')

    def test_report_scores_fallback_and_screen_calculator_separately(self):
        base=dict(pair_id='pair',source_group='source',target_box=[0,0,10,10],owner_box=[0,0,40,40],
                  keypoints={'left_shoulder':[10,10],'right_shoulder':[20,10]})
        gold=[dict(base,sample_id='body',frame='body',question='人物的手属于其自身的左侧还是右侧？',semantic_answer='right'),
              dict(base,sample_id='screen',frame='screen',question='人物的手中心位于双肩中点的画面左侧还是画面右侧？',semantic_answer='left')]
        predictions={g:[dict(sample_id=r['sample_id'],raw={'text':json.dumps({'semantic_answer':r['semantic_answer']}),'elapsed_seconds':1}) for r in gold]
                     for g in ('A','V0','VD','C0','CR','CT')}
        predictions['CT'][1]['raw']['text']='{"semantic_answer":"unknown"}'
        tools={r['sample_id']:dict(status='unavailable',observations={},elapsed_seconds=2,tool_calls=1,error='no detection') for r in gold}
        metrics,_=calculate(gold,predictions,tools,[('C0','CT')])
        self.assertEqual(metrics['groups']['CT']['accuracy'],.5)
        self.assertEqual(metrics['comparisons']['C0_CT']['right_to_wrong'],1)
        self.assertEqual(metrics['calculators']['n'],1)
        self.assertEqual(metrics['calculators']['reviewed_correct'],1)
        self.assertEqual(metrics['calculators']['automatic_correct'],0)
        self.assertEqual(metrics['calculators']['automatic_unknown'],1)


class AdjudicationTests(unittest.TestCase):
    def setUp(self):
        self.form=json.loads(FORM.read_text())
        self.sub=json.loads(Path('data/annotations/assisted_reviewed_v2/accepted_adjudication.json').read_text())
        self.rows=read_jsonl(DATA)

    def test_accepted_and_unconfirmed(self):
        self.assertEqual(len(validate_submission(self.sub,self.rows,self.form)),2)
        self.sub['decisions'][0]['confirmed']=False
        with self.assertRaisesRegex(ValueError,'unconfirmed'):
            validate_submission(self.sub,self.rows,self.form)

    def test_source_duplicate_and_geometry_rejected(self):
        for mutate in (
            lambda s:s.update(source_data_sha256='wrong'),
            lambda s:s['decisions'].append(copy.deepcopy(s['decisions'][0])),
            lambda s:s['decisions'][0]['target_box'].__setitem__(0,0),
            lambda s:s['decisions'][0].update(body_answer='left'),
        ):
            s=copy.deepcopy(self.sub);mutate(s)
            with self.assertRaises(ValueError):validate_submission(s,self.rows,self.form)


if __name__=='__main__':unittest.main()
