"""Test train-audit integrity, outcome accounting and blinded sampling.

Usage: unittest discovery. Synthetic records exercise rejection and privacy;
these tests produce no scientific evidence and never initialize a model.
"""
import importlib.util
import unittest
from unittest.mock import patch
from pathlib import Path

spec = importlib.util.spec_from_file_location('query_audit', Path(__file__).parents[1]/'scripts/audit_tool_opportunities.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class AuditTests(unittest.TestCase):
    def fixture(self):
        gold=[];inputs={};tools={};direct={};fixed={};actions={}
        for i,(c,f,status) in enumerate([('left','left','ok'),('left','right','ok'),('right','left','ok'),('right','right','ok'),('right','left','unavailable')]):
            sid=str(i); question='红衣球员拿球的手属于其自身的左侧还是右侧？'
            gold.append(dict(sample_id=sid,source_group=sid,split='train',evidence_verified=False,question=question,
                             frame='body',semantic_answer='left',target_box=[0,0,2,2],owner_box=[0,0,4,4]))
            inputs[sid]=dict(question=question,image_sha256='image')
            tools[sid]=dict(queries=a.queries(question),image_sha256='image',status=status,tool_calls=3,elapsed_seconds=1,
                observations=dict(target_box=[0,0,2,2],subject_box=[0,0,4,4]) if status=='ok' else {})
            for target,answer,state in [(direct,c,False),(fixed,f,True)]:
                value={'semantic_answer':answer}
                if state:value['state']=dict(frame='body',target_box=[0,0,2,2],owner_box=[0,0,4,4],body_identity='left')
                target[sid]=dict(raw={'text':a.json.dumps(value)},semantic_answer=answer,reason=None)
            actions[sid]=dict(target={'action':'locate' if c=='right' and f=='left' and status=='ok' else 'answer'})
        return gold,inputs,tools,direct,fixed,actions

    def test_outcomes_and_failure_not_tool_gain(self):
        r=a.audit(*self.fixture());s=a.summarize(r)
        self.assertEqual(s['outcomes'],dict(both_correct=1,harm=1,correction=2,both_wrong=1))
        self.assertEqual(s['eligible_locate'],1)
        self.assertEqual(s['hindsight_union_correct'],4)
        self.assertEqual(s['iou_denominator'],4)

    def test_rejects_missing_extra_duplicate(self):
        with self.assertRaises(ValueError):a.keyed([{'sample_id':'a'},{'sample_id':'a'}])
        for extra in (False,True):
            args=self.fixture()
            if extra:args[1]['extra']={}
            else:del args[1]['0']
            with self.assertRaises(ValueError):a.audit(*args)

    def test_rejects_wrong_split_cached_answer_query_and_action(self):
        for index,field,value in [(0,'split','dev'),(3,'semantic_answer','right'),(2,'queries',{}),(5,'target',{'action':'locate'})]:
            args=self.fixture(); target=args[index][0] if index==0 else args[index]['0'];target[field]=value
            with self.assertRaises(ValueError):a.audit(*args)

    def test_parse_failure_not_repaired(self):
        args=self.fixture();args[3]['0'].update(raw={'text':'```json\n{"semantic_answer":"left"}\n```'},semantic_answer=None,reason='bad')
        with self.assertRaises(ValueError):a.audit(*args) # cached reason must match actual strict parser

    def test_query_negative_collision_and_lexical_flags(self):
        positive=a.queries('红衣球员拿球的手属于其自身的左侧还是右侧？')
        negative=a.queries('红衣球员没有拿球的手属于其自身的左侧还是右侧？')
        self.assertEqual(positive['target_query'],negative['target_query'])
        self.assertNotIn('target_negation_not_encoded',a.flags(positive))
        self.assertIn('target_negation_not_encoded',a.flags(negative))
        self.assertIn('racket_mapped_to_ball',a.flags(a.queries('红衣球员未握球拍的手属于其自身的左侧还是右侧？')))

    def test_sampling_stable_unique_sources(self):
        records=[dict(source_group=str(i)) for i in range(60)]*2
        x=a.sample_sources(records)
        self.assertEqual(x,a.sample_sources(list(reversed(records))))
        self.assertEqual(len(set(x)),40)

    def test_packet_excludes_gold_predictions_and_flags(self):
        args=self.fixture();args[0][0]['image']='test.png'
        with patch.object(a.Image, 'open') as image:
            image.return_value.__enter__.return_value.size=(4,4)
            packet=a.blind_packet(args[0],args[1],args[2],['0'])
        self.assertIsNone(packet[0]['human_review'])
        for key in ('semantic_answer','body_identity','outcome','query_flags','target_box','owner_box'):
            self.assertNotIn(key,packet[0])
        self.assertNotIn('gold',packet[0])
        page=a.review_html(packet)
        self.assertIn('textarea',page)
        self.assertNotIn('C0_correct',page)


if __name__=='__main__':unittest.main()
