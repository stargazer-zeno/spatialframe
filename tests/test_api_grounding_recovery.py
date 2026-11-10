"""Check fresh API-grounding boundaries, numeric boxes, and actual-tool provenance.

Unittest only; API mocked. Existing V5 tests cover missing-pose rejection and
publication denominators; this verifies the extra localization backend contract.
"""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
from PIL import Image
from mirrorframe.api_grounding_recovery import validate,ground,selected_tool

class ApiGroundingTests(unittest.TestCase):
    def test_predictions_must_be_finite_ordered_normalized_boxes(self):
        good=dict(supported=True,owner_box=[0,0,1000,1000],target_box=[10,20,30,40],reason='visible hand')
        self.assertEqual(validate(good),good)
        for b in ([0,0,float('nan'),40],[0,0,1001,40],[30,0,10,40],[True,0,10,40]):
            with self.assertRaises(ValueError):validate(dict(good,target_box=b))
        with self.assertRaises(ValueError):validate(dict(good,body_identity='left'))
        self.assertEqual(validate(dict(supported=False,owner_box=None,target_box=None,reason='occluded'))['supported'],False)

    def test_fresh_public_image_and_question_not_annotation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'gold_right_secret.jpg';Image.new('RGB',(20,20)).save(p);captured=[]
            def fake(cfg,payload,**kwargs):
                captured.append(payload);return dict(status='ok',value=dict(supported=False,owner_box=None,target_box=None,reason='uncertain'))
            with patch('mirrorframe.api_grounding_recovery.api_json',fake):r=ground({},p,'current question')
            self.assertEqual(r['status'],'ok');self.assertNotIn('gold_right_secret',str(captured));self.assertIn('current question',str(captured))

    def test_backend_explicit_not_dino_or_gold(self):
        r=selected_tool(dict(candidates=[]),None,(20,20))
        self.assertEqual(r['status'],'unavailable');self.assertFalse(r['is_gold'])
        self.assertEqual(r['recovery_version'],'tool_recovery_v6_api')

class ApiPoseRecoveryTests(unittest.TestCase):
    def test_selected_target_is_measured_candidate_not_api_target_guess(self):
        from mirrorframe.api_pose_recovery import selected_tool as tool
        record=dict(family='shoulder',candidates=[dict(id='C001',box=[10,10,20,20],owner_index=0,origin='rtmw_joint_envelope')],owners=[dict(box=[0,0,100,100],raw_pose=dict(points=[[50.,50.] for _ in range(133)],scores=[.9]*133))],ignored_api_target_box=[90,90,99,99])
        result=tool(record,'C001',(100,100))
        self.assertEqual(result['status'],'ok');self.assertEqual(result['observations']['target_box'],[10,10,20,20])
        self.assertEqual(result['recovery_version'],'tool_recovery_v7_api_pose');self.assertFalse(result['is_gold'])
