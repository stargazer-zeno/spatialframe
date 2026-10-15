"""Verify schema projection for metrics never edits raw or repairs model answers.

Usage: unittest discovery; synthetic outputs distinguish declared answers from
auxiliary self-reported identity and ensure malformed state remains an error.
Component-cost tests ensure failed tools are charged and diagnostic review is not
misrepresented as a measured automatic pipeline.
"""
import copy
import json
import unittest
from mirrorframe.input_search_report import project, pipeline_cost
from mirrorframe.input_variants import parse


class InputReportTests(unittest.TestCase):
    def record(self,text,group='SR'):
        answer,reason=parse(text,group)
        return dict(sample_id='s',group=group,raw=dict(text=text,generated_tokens=30),semantic_answer=answer,reason=reason)

    def test_state_does_not_correct_declared_answer(self):
        text=json.dumps(dict(state=dict(frame='body',body_identity='right',target_box=[1,2,3,4],owner_box=[0,0,5,5]),semantic_answer='left'))
        row=self.record(text);before=copy.deepcopy(row);result=project([row])
        self.assertEqual(row,before)
        self.assertEqual(json.loads(result[0]['raw']['text']),{'semantic_answer':'left'})
        self.assertEqual(result[0]['raw']['generated_tokens'],30)

    def test_invalid_state_is_not_salvaged(self):
        row=self.record('{"state":{},"semantic_answer":"left"}')
        self.assertIsNone(row['semantic_answer'])
        self.assertEqual(project([row])[0]['raw']['text'],'')
        self.assertIn('"left"',row['raw']['text'])

    def test_cached_answer_tampering_rejected(self):
        row=self.record('{"semantic_answer":"right"}','C0');row['semantic_answer']='left'
        with self.assertRaises(ValueError):project([row])

    def test_failed_and_reused_calls_are_charged(self):
        records=[dict(sample_id='failed',raw=dict(elapsed_seconds=2)),
                 dict(sample_id='ok',raw=dict(elapsed_seconds=3))]
        tools={'failed':dict(status='unavailable',tool_calls=2,elapsed_seconds=10,reused_from='old'),
               'ok':dict(status='ok',tool_calls=4,elapsed_seconds=20,reused_from=None)}
        result=pipeline_cost('CT',records,tools)
        self.assertEqual(result['tool_plus_answer_seconds'],35)
        self.assertEqual(result['tool_calls'],6)
        self.assertEqual(result['unavailable_questions'],1)
        self.assertEqual(result['reused_tool_questions'],1)
        for group in ('C0','FR'):
            result=pipeline_cost(group,records,tools)
            self.assertEqual(result['tool_plus_answer_seconds'],5)
            self.assertEqual(result['tool_calls'],0)
            self.assertFalse(result['reviewed_geometry_cost_included'])


if __name__=='__main__':unittest.main()
