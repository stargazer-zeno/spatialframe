"""Check V4 query isolation, negation, and actual detector/pose recovery with stubs."""
import unittest
from PIL import Image
import numpy as np
from mirrorframe.tool_recovery_v4 import validate_plan, RecoveryLocator


def query():
    return dict(supported=True,owner_queries=['surfer wearing black.'],target_queries=['foot at front of surfboard.'],anchor_family='hip',direction=None,warnings=[])


class RecoveryTests(unittest.TestCase):
    def test_no_gold_or_negation_in_query(self):
        self.assertTrue(validate_plan(query(),'黑衣冲浪者的前脚属于其自身的左侧还是右侧？')['supported'])
        with self.assertRaises(ValueError):validate_plan(dict(query(),target_box=[0,0,3,3]),'问题')
        with self.assertRaises(ValueError):validate_plan(query(),'未握球拍的手属于其自身的左侧还是右侧？')
        with self.assertRaises(ValueError):validate_plan(dict(query(),direction='left'),'冲浪者的脚')

    def test_geometry_comes_from_detectors_and_bounded_pose_retry(self):
        loc=RecoveryLocator.__new__(RecoveryLocator);loc.device='cpu';calls=[]
        def detect(im,text):
            return [dict(box=[10,10,90,90],score=.9,label='person')] if 'surfer' in text else [dict(box=[2,3,12,13],score=.9,label='foot')]
        def pose(im,bboxes):
            calls.append(bboxes);points=np.full((1,17,2),50.);scores=np.full((1,17),.9 if len(calls)>1 else .1);return points,scores
        loc.detect=detect;loc.pose=pose
        rec=loc(Image.new('RGB',(100,100)),'黑衣冲浪者的脚',query())
        self.assertEqual(rec['status'],'ok');self.assertEqual(len(calls),2)
        self.assertEqual(rec['observations']['target_box'],[4,5,14,15]);self.assertFalse(rec['is_gold'])

    def test_ambiguous_owner_is_not_forced(self):
        loc=RecoveryLocator.__new__(RecoveryLocator);loc.device='cpu'
        loc.detect=lambda im,text:[dict(box=[1,1,30,90],score=.9,label='a'),dict(box=[60,1,90,90],score=.9,label='b')]
        loc.pose=lambda *a,**kw:self.fail('pose must not run')
        rec=loc(Image.new('RGB',(100,100)),'冲浪者的脚',query())
        self.assertEqual(rec['failure_kind'],'owner_detection_failed');self.assertEqual(len(rec['calls']),1)
