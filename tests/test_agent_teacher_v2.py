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
