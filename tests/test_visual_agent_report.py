"""Test independent raw audit and full-denominator selective-Agent metrics.

Run through unittest discovery. Synthetic records exercise invalid JSON, budget
violations, uncalled failures and complete paired counts without GPU inference.
"""
import copy
import tempfile
from pathlib import Path
import unittest
from mirrorframe.visual_agent_dialogue import evaluate_one
from mirrorframe.visual_agent_report import strict,reparse,metrics,copy_preserved


class Policy:
    def __init__(self,text):self.text=text
    def generate(self,history,budget):
        return dict(text=self.text,input_tokens=10,generated_tokens=8,visual_tokens=2,
                    elapsed_seconds=.1,generation_seconds=.05,peak_gpu_bytes=100)


def record(qid,text):
    r=evaluate_one(Policy(text),'image','question','C0',lambda *a:None)
    r['question_id']=qid
    return r


class AgentReportTests(unittest.TestCase):
    def test_compact_raw_is_immutable(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source';dest=Path(temp)/'copy'
            source.write_text('actual raw')
            first=copy_preserved(source,dest)
            self.assertEqual(copy_preserved(source,dest),first)
            source.write_text('changed raw')
            with self.assertRaises(ValueError):copy_preserved(source,dest)
            self.assertEqual(dest.read_text(),'actual raw')

    def test_independent_schema(self):
        for value in ('[]','[["action","locate"]]','{"action":"locate","action":"locate"}',
                      '{"action":"answer","semantic_answer":"left","gold":1}'):
            self.assertIsNone(strict(value))
    def test_raw_reparse_rejects_cached_repair(self):
        r=record('x','bad');r['semantic_answer']='left';r['reason']=None
        with self.assertRaises(ValueError):reparse(r)
    def test_budget_and_dispatch(self):
        r=record('x','{"action":"answer","semantic_answer":"left"}')
        self.assertEqual(reparse(r),'left')
        changed=copy.deepcopy(r);changed['cost']['generated_tokens']=300
        with self.assertRaises(ValueError):reparse(changed)
        changed=copy.deepcopy(r);changed['tool_requests']=1
        with self.assertRaises(ValueError):reparse(changed)
    def test_failure_keeps_pair_denominator(self):
        gold=[dict(question_id='b',semantic_answer='left',frame='body',source_group='source'),
              dict(question_id='s',semantic_answer='right',frame='screen',source_group='source')]
        rows=[record('b','bad'),record('s','{"action":"answer","semantic_answer":"right"}')]
        m,_=metrics(gold,rows)
        self.assertEqual((m['n'],m['correct'],m['pair_n'],m['pair_correct']),(2,1,1,0))
        self.assertEqual(m['status_counts']['format_failure'],1)
        self.assertEqual(m['tools']['requests'],0)
    def test_incomplete_pair_rejected(self):
        with self.assertRaises(ValueError):metrics([dict(question_id='b',semantic_answer='left',frame='body',source_group='s')],[record('b','bad')])


if __name__=='__main__':unittest.main()
