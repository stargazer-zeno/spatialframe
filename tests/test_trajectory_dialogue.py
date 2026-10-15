"""Test strict learned-action parsing and tool/gold separation.

Usage: unittest discovery. Synthetic accepted records and real-format tool
returns exercise train-only action teachers and failure handling without a GPU.
"""
import json
import unittest
from mirrorframe.trajectory_dialogue import action_target,parse_action,public_observation,tool_history


class TrajectoryDialogueTests(unittest.TestCase):
    def row(self):
        return dict(split='train',question='人物的手属于哪一侧？',frame='body',
            semantic_answer='left',body_identity='left',target_box=[1,2,3,4],owner_box=[0,0,10,10],
            label_origin='machine_assisted_human_reviewed',evidence_verified=False,
            human_review=dict(reviewer_id='001',confirmed_fields=dict(pair_verified=True,answerable=True,
                target_box=[1,2,3,4],owner_box=[0,0,10,10],identity='left')))

    def fixed(self,answer):
        return json.dumps(dict(semantic_answer=answer,state=dict(frame='body',target_box=None,
            owner_box=None,body_identity='unknown')))

    def test_counterfactual_teacher_and_dev_rejection(self):
        row=self.row();wrong='{"semantic_answer":"right"}';right='{"semantic_answer":"left"}'
        self.assertEqual(action_target(row,wrong,self.fixed('left'),'ok'),{'action':'locate'})
        for direct,fixed,status in ((right,'left','ok'),(wrong,'right','ok'),(wrong,'left','unavailable')):
            self.assertEqual(action_target(row,direct,self.fixed(fixed),status),
                             {'action':'answer','semantic_answer':'left'})
        row['split']='dev'
        with self.assertRaises(ValueError):action_target(row,wrong,self.fixed('left'),'ok')

    def test_strict_actions(self):
        for text in ('```json\n{"action":"locate"}\n```','{"action":"locate","gold":"left"}',
                     '{"action":"locate","action":"locate"}','{"action":"answer"}',
                     '{"action":"answer","semantic_answer":"LEFT"}'):
            self.assertIsNotNone(parse_action(text)[1])
        self.assertEqual(parse_action('{"action":"locate"}'),({'action':'locate'},None))

    def test_tool_whitelist_and_failure(self):
        tool=dict(status='ok',observations=dict(target_box=[1,2,3,4],subject_box=[0,0,10,10],
            anonymous_anchors=[[1,1],[2,2]],gold='SECRET'),selected_owner=dict(score=.7),
            selected_target=dict(score=.8),sample_id='SECRET',error='SECRET',view_path='overlay.png')
        self.assertNotIn('SECRET',json.dumps(public_observation(tool)))
        failed=dict(status='unavailable',observations={},error='SECRET',view_path='should_not_load.png')
        history=tool_history('original.png','current question',failed)
        self.assertEqual(sum(part.get('type')=='image' for turn in history if isinstance(turn['content'],list)
                             for part in turn['content']),1)
        self.assertNotIn('SECRET',json.dumps(history))
        failed['observations']={'target_box':[1,2,3,4]}
        with self.assertRaises(ValueError):public_observation(failed)
