"""Exercise development public input restrictions and point-to-option semantics.

Uses synthetic images' metadata and fake geometric outputs, without scores or API calls.
"""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import animal_pose_development as dev


class DevObservationTest(unittest.TestCase):
    def setUp(self):
        self.row=dict(id='q',source_group='s',image_sha256='h',question_sha256='p',category='animal',
             options=['A. Right posterior','B. Left hind','C. Right front','D. Left front'],box=[10,10,20,20],
             target_status='visible_target',tool_files={},target_request=True)

    def test_trigger_requires_four_complete_anatomical_slots(self):
        self.assertTrue(dev.eligible(self.row))
        self.assertFalse(dev.eligible(dict(self.row,category='human')))
        self.assertFalse(dev.eligible(dict(self.row,options=self.row['options'][:-1])))
        self.assertFalse(dev.eligible(dict(self.row,options=self.row['options'][:3]+self.row['options'][:1])))

    def test_published_semantics_use_public_option_order(self):
        exp=dev.feature(self.row,dict(points={'left_hind':[11,11]},receipt='r',status='ok'))
        self.assertEqual((exp['unique_match_option'],exp['matched_anatomy']),(1,'left_hind'))
        self.assertTrue(exp['pose_request']);self.assertTrue(exp['target_request'])
        self.assertFalse({'gold','answer','direct','parent','score','prediction'}&set(exp))
        fail=dev.feature(self.row,dict(points={'left_hind':[11,11],'right_front':[20,20]},receipt='r',status='ok'))
        self.assertIsNone(fail['unique_match_option'])

    def test_target_fallback_has_no_pose_receipt(self):
        x=dev.feature(dict(self.row,box=None,target_status='target_not_visible'))
        self.assertFalse(x['pose_request']);self.assertTrue(x['target_request']);self.assertIsNone(x['pose_receipt_sha256'])
        with self.assertRaises(ValueError):dev.feature(self.row)
