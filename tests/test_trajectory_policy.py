"""Verify learned dispatch, lazy tool access and per-question output budgets.

Run via unittest discovery; scripted model replies exercise orchestration only,
not model accuracy. No synthetic reply is used as an experimental prediction.
"""
import json
import unittest
from mirrorframe.trajectory_policy import evaluate_one


class ScriptedPolicy:
    def __init__(self,replies):self.replies=iter(replies);self.calls=[]
    def generate(self,history,budget):
        self.calls.append((history,budget))
        text,tokens=next(self.replies)
        return dict(text=text,generated_tokens=tokens,input_tokens=50,visual_tokens=20,elapsed_seconds=.1)


class TrajectoryPolicyTests(unittest.TestCase):
    item=dict(image='original.png',question='人的手属于其自身的左侧还是右侧？')
    def state(self):
        return json.dumps(dict(semantic_answer='left',state=dict(frame='body',body_identity='left',target_box=None,owner_box=None)))

    def test_answer_and_invalid_action_never_access_tool(self):
        def forbidden():raise AssertionError('tool accessed before a call')
        for text in ('{"action":"answer","semantic_answer":"right"}','invalid'):
            policy=ScriptedPolicy([(text,10)])
            result=evaluate_one(policy,self.item,'DYNAMIC',forbidden)
            self.assertEqual(result['tool_invocations'],0)
            self.assertEqual(len(policy.calls),1)
            self.assertEqual(policy.calls[0][1],32)
        self.assertIsNone(result['semantic_answer'])
        self.assertIsNotNone(result['reason'])

    def test_actual_action_preserved_and_failure_charged(self):
        calls=[]
        action=' {"action": "locate"} '
        policy=ScriptedPolicy([(action,9),(self.state(),80)])
        def provider():
            calls.append(1)
            return dict(status='unavailable',observations={},tool_calls=2,elapsed_seconds=4.)
        result=evaluate_one(policy,self.item,'DYNAMIC',provider)
        self.assertEqual(len(calls),1)
        self.assertEqual(policy.calls[1][1],247)
        self.assertEqual(policy.calls[1][0][1]['content'],action)
        self.assertEqual(result['generated_tokens'],89)
        self.assertEqual(result['tool_calls'],2)
        self.assertEqual(result['tool_seconds'],4.)
        self.assertEqual(result['semantic_answer'],'left')

    def test_fixed_uses_same_tool_without_learned_decision(self):
        tool=dict(status='unavailable',observations={},tool_calls=1,elapsed_seconds=2.)
        policy=ScriptedPolicy([(self.state(),80)])
        result=evaluate_one(policy,self.item,'FIXED',lambda:tool)
        self.assertEqual(len(policy.calls),1)
        self.assertEqual(policy.calls[0][1],256)
        self.assertEqual(result['tool_invocations'],1)

    def test_budget_overrun_rejected(self):
        policy=ScriptedPolicy([('{"action":"answer","semantic_answer":"left"}',257)])
        with self.assertRaisesRegex(ValueError,'budget'):
            evaluate_one(policy,self.item,'DYNAMIC',lambda:None)
