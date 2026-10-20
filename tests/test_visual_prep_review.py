"""Exercise review provenance, missing geometry and frozen replacement order.

Usage: unittest discovery. Synthetic review records cannot become human receipts.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from mirrorframe.visual_prep_review import finalize_geometry
from mirrorframe.visual_prep_batches import next_rows


class ReviewTests(unittest.TestCase):
    def test_missing_reference_is_not_a_valid_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet=Path(tmp)/'sheet';sheet.write_bytes(b'reviewed pixels')
            first={'index':1}
            item=dict(sample_id='one',image_width=100,image_height=100,part='human_upper_limb',assistant_review=first,reviewed_geometry={})
            keys=[s+'_'+p for p in ('shoulder','elbow','wrist','hip','knee','ankle') for s in ('left','right')]
            points={k:dict(position=None,available=False) for k in keys}
            points['left_shoulder']=dict(position=[20,20],available=True)
            d=dict(sample_id='one',status='verified',identity='left',owner_box=[0,0,100,100],target_box=[70,30,80,40],keypoints=points,
                review_sheet=str(sheet),review_sheet_sha256=hashlib.sha256(sheet.read_bytes()).hexdigest(),
                first_pass_sha256=hashlib.sha256(json.dumps(first,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),human_review=None,group_approval=None,accepted=False)
            finalize_geometry(item,d)
            self.assertFalse(item['valid_pending_pair']);self.assertEqual(item['geometry_status'],'missing_anchors')
            points['right_shoulder']=dict(position=[40,20],available=True)
            labels=finalize_geometry(item,d)
            self.assertTrue(item['valid_pending_pair']);self.assertEqual(labels['screen_answer'],'right')
            self.assertEqual(item['reviewed_geometry']['edges'],[['left_shoulder','right_shoulder']])
            d['accepted']=True
            with self.assertRaises(ValueError):finalize_geometry(item,d)
            d['accepted']=False;sheet.write_bytes(b'changed pixels')
            with self.assertRaises(ValueError):finalize_geometry(item,d)

    def test_replacements_preserve_order_and_exhaust_only_their_stratum(self):
        queue=[dict(sample_id=str(i),destination='train' if i<5 else 'internal_eval',part='human_upper_limb') for i in range(8)]
        rows=next_rows(queue,[queue[0]],{'train/human_upper_limb':158,'internal_eval/human_upper_limb':46})
        self.assertEqual([r['sample_id'] for r in rows],['1','2','5','6','7'])
