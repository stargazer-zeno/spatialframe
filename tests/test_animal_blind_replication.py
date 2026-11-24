"""Test 610-source replication fallback and the downstream public evidence boundary.

Run with unittest discovery. Cases use local synthetic evidence and send no requests.
"""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import animal_blind_replication as replica


class ReplicationTest(unittest.TestCase):
    def test_missing_target_skips_request_and_keeps_two_real_baselines(self):
        row=dict(id='q',source_group='s',image_sha256='h',box=None,target_status='target_not_visible',
                 direct=1,parent=2,options=['A. left fore','B. right fore','C. left hind','D. right hind'],
                 question_sha256='q_hash',tool_files={'original/tool.json':'h'})
        r=replica.observe(row,{},None)
        self.assertEqual((r['augmented_direct'],r['augmented_parent']),(1,2))
        self.assertIsNone(r['receipt_sha256'])
        export=replica.features(dict(row,gold='A'),dict(r,gold='A'),'replication610')
        self.assertEqual(export['pose_status'],'not_requested_no_eligible_target')
        self.assertFalse({'gold','parent','direct','augmented_parent','augmented_direct','options','question'}&export.keys())
        self.assertIsNone(export['matched_anatomy'])

    def test_partial_coverage_denom_and_cross_arm_differences(self):
        common=dict(target_status='visible_target',pose_status='ok',reason='unique_match',match=1,gold=1)
        a=dict(common,source_group='a',parent=0,direct=1,augmented_parent=1,augmented_direct=1)
        b=dict(common,source_group='b',parent=0,direct=1,match=None,augmented_parent=0,augmented_direct=1)
        scores=replica.metrics([a,b])
        self.assertEqual(scores['rows'],2);self.assertEqual(scores['match_total'],1)
        self.assertEqual(scores['comparisons']['parent']['pp'],50.)
        self.assertEqual(scores['comparisons']['direct']['pp'],0.)
        with self.assertRaises(ValueError):replica.metrics([a,a])
