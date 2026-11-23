"""Regression checks for offline action provenance and missing supervised traces."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_native_agent_trajectories import verify_supervision


class TraceSupervisionTest(unittest.TestCase):
    def test_teacher_direct_does_not_label_a_student_correction_as_autonomous(self):
        teacher = {'action':'answer','answer':'A'}
        demo = {'action':'tool','source':'forced_student','answer':'A'}
        hard = {'answer':'A'}
        self.assertEqual(verify_supervision(demo,hard,teacher,'B','A','A',True),'fixed')
        for invalid in (None, dict(demo,source='teacher')):
            with self.assertRaises(AssertionError):
                verify_supervision(invalid,hard,teacher,'B','A','A',True)

    def test_both_right_masks_action_preference(self):
        demo = {'action':'answer','mask_action':True,'answer':'B'}
        self.assertEqual(verify_supervision(demo,None,{},'B','B','B',True),'both_right')
        with self.assertRaises(AssertionError):
            verify_supervision(dict(demo,mask_action=False),None,{},'B','B','B',True)
