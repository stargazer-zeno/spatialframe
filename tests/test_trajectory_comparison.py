"""Verify cross-checkpoint deltas and strict coverage/raw parsing.

Usage: unittest discovery. Synthetic paired outcomes test aggregate comparisons;
no fixture is treated as trained-model evidence or a development score.
"""
import copy
import json
import unittest
from mirrorframe.trajectory_comparison import compare


class ComparisonTests(unittest.TestCase):
    def rows(self):
        gold = [dict(sample_id=f'{side}_{frame}', pair_id=side, source_group=side,
                     frame=frame, semantic_answer=side) for side in ('left','right') for frame in ('body','screen')]
        def predictions(answers):
            return [dict(sample_id=r['sample_id'],group='C0',tool_invocations=0,
                         generated_tokens=10,semantic_answer=a,reason=None,
                         turns=[{'raw':dict(text=json.dumps({'semantic_answer':a}),generated_tokens=10)}]) for r,a in zip(gold,answers)]
        return gold, predictions(['left','right','left','right']), predictions(['left','left','right','left'])

    def test_single_pair_and_class_changes(self):
        gold,a,b = self.rows(); untouched=copy.deepcopy((a,b)); result=compare(gold,a,b)
        self.assertEqual(result['correct_before'],2)
        self.assertEqual(result['correct_after'],3)
        self.assertEqual((result['wrong_to_right'],result['right_to_wrong']),(2,1))
        self.assertEqual((result['pairs']['wrong_to_right'],result['pairs']['right_to_wrong']),(1,0))
        self.assertEqual(result['classes']['body_right']['net_accuracy_change'],1)
        self.assertEqual(result['classes']['screen_right']['net_accuracy_change'],-1)
        self.assertEqual((a,b),untouched)

    def test_no_silent_missing_duplicate_or_incomplete_pair(self):
        gold,a,b = self.rows()
        for altered in (b[:-1],b[:-1]+[b[0]]):
            with self.assertRaisesRegex(ValueError,'coverage'):compare(gold,a,altered)
        with self.assertRaisesRegex(ValueError,'gold pairs'):compare(gold[:-1],a[:-1],b[:-1])

    def test_reject_cached_answer_repair(self):
        gold,a,b = self.rows();b[0]['semantic_answer']='right'
        with self.assertRaisesRegex(ValueError,'cached parse'):compare(gold,a,b)
