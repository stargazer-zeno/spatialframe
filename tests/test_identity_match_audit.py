"""Exercise independent audit rejection of confounded or incomplete training data.

Usage: unittest discovery. Synthetic records test audit invariants only; they are
not experimental predictions or additions to accepted training data.
"""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from check_identity_match import check_targets, cluster_interval


class MatchedAuditTests(unittest.TestCase):
    def setUp(self):
        self.gold = {'q': dict(source_group='source', frame='screen',
            target_box=[1,2,3,4],owner_box=[0,0,9,9],body_identity='left',semantic_answer='right')}
        self.left = []
        for slot in (0,1):
            target = dict(semantic_answer='right')
            if slot:
                target['state'] = dict(frame='screen',target_box=[1,2,3,4],
                                       owner_box=[0,0,9,9],auxiliary_side='left')
            self.left.append(dict(sample_id='q',slot=slot,split='train',view='original',
                source_group='source',evidence_verified=False,task='state' if slot else 'answer',
                prompt='common',target=target))
        self.right = copy.deepcopy(self.left)
        self.right[1]['target']['state']['auxiliary_side'] = 'right'

    def test_valid_content_only_difference(self):
        result = check_targets(self.gold,self.left,self.right)
        self.assertEqual(result['different_targets'],1)
        self.assertEqual(result['expected_different_targets'],1)

    def test_group_hint_in_prompt_rejected(self):
        self.right[1]['prompt'] += ' repeat answer'
        with self.assertRaisesRegex(AssertionError,'group-dependent input'):
            check_targets(self.gold,self.left,self.right)

    def test_duplicate_slot_cannot_replace_missing_slot(self):
        self.left[1] = copy.deepcopy(self.left[0]); self.right[1] = copy.deepcopy(self.right[0])
        with self.assertRaisesRegex(AssertionError,'duplicate/unknown'):
            check_targets(self.gold,self.left,self.right)

    def test_wrong_auxiliary_labels_rejected(self):
        self.right[1]['target']['state']['auxiliary_side'] = 'left'
        with self.assertRaisesRegex(AssertionError,'incorrect or additional'):
            check_targets(self.gold,self.left,self.right)

    def test_both_groups_same_unplanned_field_rejected(self):
        for group in (self.left,self.right):
            group[1]['target']['state']['gold_hint'] = 'right'
        with self.assertRaisesRegex(AssertionError,'incorrect or additional'):
            check_targets(self.gold,self.left,self.right)

    def test_bootstrap_preserves_within_source_dependence(self):
        correlated = [('a', 0)] * 100 + [('b', 1)] * 100
        independent = [(str(i), int(i >= 100)) for i in range(200)]
        self.assertEqual(cluster_interval(correlated), [0.0, 1.0])
        low, high = cluster_interval(independent)
        self.assertGreater(low, 0.0)
        self.assertLess(high, 1.0)
