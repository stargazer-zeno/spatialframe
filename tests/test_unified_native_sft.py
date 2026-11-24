"""Check the raw route view and teacher-label separation in unified SFT."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from unified_native_sft import ACTIONS, released, route_prompt


class UnifiedSFTTest(unittest.TestCase):
    def test_route_image_has_no_target_crop(self):
        x=dict(image='raw',question='Which foot?',options=['A. Left','B. Right'],crop=[1,2,3,4])
        r=route_prompt(x)
        self.assertIsNone(r['crop'])
        self.assertEqual(r['image'],'raw')
        self.assertEqual(r['options'],ACTIONS)
        self.assertIn('B. Right',r['question'])
        self.assertEqual(x['crop'],[1,2,3,4])

    def test_release_mask_and_call_targets(self):
        rows=released('demos')
        self.assertEqual(sum(r.get('mask_action',False) for r in rows),1248)
        self.assertEqual(sum(r['action']=='tool' and not r.get('mask_action',False) for r in rows),108)
