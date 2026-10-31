"""Test strict fair-teacher supervision eligibility and split isolation.

Usage: unittest discovery; synthetic adversarial outputs and accepted input
identities exercise format/unknown/unavailable exclusion and leakage rejection.
"""
import copy
import unittest
from mirrorframe.agent_teacher_v2_data import classify
from mirrorframe.agent_teacher_v2 import isolation
from mirrorframe.pipeline_resources import ART
from mirrorframe.io import read_jsonl


def ans(value):return '{"action":"answer","semantic_answer":"'+value+'"}'


class FairTeacherTests(unittest.TestCase):
    def test_only_legal_content_error_creates_call(self):
        self.assertTrue(classify(ans('right'),ans('left'),'left','ok')['call'])
        for text in ('bad',ans('unknown'),'{"action":"locate"}', '```'+ans('right')+'```'):
            r=classify(text,ans('left'),'left','ok')
            self.assertFalse(r['call']);self.assertFalse(r['active'])
        self.assertFalse(classify(ans('right'),ans('left'),'left','unavailable')['call'])

    def test_direct_and_masked_slots(self):
        for text in (ans('right'),'bad',ans('unknown')):
            r=classify(ans('left'),text,'left','ok')
            self.assertTrue(r['direct']);self.assertTrue(r['active'])
        for d,t in ((ans('left'),ans('left')),(ans('right'),ans('right'))):
            self.assertFalse(classify(d,t,'left','ok')['active'])

    def test_unavailable_keeps_cross_statistics(self):
        r=classify(ans('left'),ans('right'),'left','unavailable')
        self.assertEqual(r['category'],'tool_unavailable')
        self.assertEqual(r['correctness_category'],'direct_correct_tool_wrong')
        self.assertTrue(r['direct'])

    def test_duplicate_schema_rejected(self):
        r=classify('{"action":"answer","semantic_answer":"right","semantic_answer":"left"}',ans('left'),'left','ok')
        self.assertTrue(r['d_format_failure']);self.assertFalse(r['call'])

    def test_actual_isolation_and_injected_leak(self):
        rows=read_jsonl(ART/'inputs.jsonl');self.assertEqual(isolation(rows)['status'],'passed')
        bad=copy.deepcopy(rows)
        train=next(r for r in bad if r['split']=='old_train')
        pair=next(r['pair_id'] for r in bad if r['split']=='calibration')
        for r in bad:
            if r['pair_id']==pair:r['source_group']=train['source_group']
        with self.assertRaisesRegex(ValueError,'split leakage'):isolation(bad)


class ZeroContributionTests(unittest.TestCase):
    def test_inactive_preserves_gradient_and_never_calls_ce(self):
        import torch
        from types import SimpleNamespace
        from mirrorframe.agent_teacher_v2_training import backward_slot
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.tensor([0.,1.]));self.calls=0
            def forward(self,labels):
                self.calls+=1
                if torch.all(labels==-100):raise AssertionError('all-mask CE executed')
                return SimpleNamespace(loss=torch.nn.functional.cross_entropy(self.weight[None,:],labels))
        m=Tiny();batch={'labels':torch.tensor([0])}
        self.assertEqual(backward_slot(m,batch,False,8),0.)
        self.assertEqual(m.calls,0);self.assertIsNone(m.weight.grad)
        self.assertTrue(torch.all(batch['labels']==-100))
        backward_slot(m,{'labels':torch.tensor([0])},True,8)
        before=m.weight.grad.clone();self.assertGreater(before.abs().sum(),0)
        backward_slot(m,{'labels':torch.tensor([1])},False,8)
        self.assertTrue(torch.equal(before,m.weight.grad));self.assertEqual(m.calls,1)
        self.assertTrue(torch.isfinite(m.weight.grad).all())


class MatchedDatasetTests(unittest.TestCase):
    def rows(self,arm):
        rows=[]
        for i in range(1280):
            target={'action':'answer','semantic_answer':'left'}
            common=dict(question_id=str(i),split='old_train')
            rows.extend([dict(common,task='decision',call=i==0,active=i<2,weight=int(i<2),
                history=[{'role':'user'}],target={'action':'locate'} if i==0 and arm=='Agent-v2' else target),
                dict(common,task='tool_answer',call=False,active=True,weight=1,
                    history=[{'role':'user'},{'role':'assistant'},{'role':'tool'}],target=target)])
        return rows

    def test_matched_masks_and_targets(self):
        from unittest.mock import patch
        from mirrorframe.agent_teacher_v2_controller import matched_data
        a,b=self.rows('A-Control'),self.rows('Agent-v2')
        with patch('mirrorframe.agent_teacher_v2_controller.read_jsonl',side_effect=[a,b]):
            result=matched_data()
        self.assertEqual(result['active_records'],1282);self.assertEqual(result['changed_targets'],1)
        b[4]['active']=True;b[4]['weight']=1
        with patch('mirrorframe.agent_teacher_v2_controller.read_jsonl',side_effect=[a,b]):
            with self.assertRaisesRegex(ValueError,'outside target'):matched_data()
