"""Check compact autonomous tool routing, no invented calls and final budget.

Use unittest with synthetic public inputs and mock policies/tools; no GPU.
"""
import tempfile
import unittest
from mirrorframe.single_turn_agent import rollout, schedule


class FakePolicy:
    def __init__(self,text):self.text=text;self.calls=[]
    def generate(self,h,budget,prefix=''):
        self.calls.append((h,budget,prefix))
        return dict(text=self.text if len(self.calls)==1 else '{"action":"answer","semantic_answer":"left"}',generated_tokens=7)


class AgentTests(unittest.TestCase):
    def test_no_call_without_locate(self):
        item=dict(image='public',question='question',gold='SECRET')
        for text in ('{"action":"answer","semantic_answer":"right"}','bad output'):
            p=FakePolicy(text)
            def forbidden(*args):raise AssertionError('invented call')
            r=rollout(p,item,'DYNAMIC',forbidden,'.')
            self.assertEqual(r['tool_requests'],0);self.assertEqual(len(r['turns']),1)
            self.assertNotIn('SECRET',str(r['turns'][0]['history']))

    def test_actual_call_and_compact_failure(self):
        p=FakePolicy('{"action":"locate"}');calls=[]
        def provider(image,question):calls.append((image,question));return dict(status='unavailable')
        with tempfile.TemporaryDirectory() as out:r=rollout(p,dict(image='public',question='q'),'DYNAMIC',provider,out)
        self.assertEqual(calls,[('public','q')]);self.assertEqual(r['tool_requests'],1)
        self.assertEqual(len(r['turns'][1]['history']),1);self.assertEqual(p.calls[1][1],249)
        self.assertEqual(r['semantic_answer'],'left')

    def test_schedule_final_nonzero(self):
        self.assertEqual(schedule(1,67),.25);self.assertEqual(schedule(4,67),1.)
        self.assertAlmostEqual(schedule(67,67),.1)
        with self.assertRaises(ValueError):schedule(68,67)
