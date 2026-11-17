"""Checks for nested supervision leakage and conservative training eligibility."""
import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('audit',Path(__file__).resolve().parents[1]/'scripts/annotation/audit_full_candidate_inputs.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class InputAuditTests(unittest.TestCase):
    def test_nested_supervision_detected(self):
        self.assertEqual(m.forbidden_paths({'metadata':[{'body_side':'left'}]}),['metadata[0].body_side'])
    def test_original_options_are_allowed(self):
        self.assertEqual(m.forbidden_paths({'options':['Left','Right'],'option_mapping':{'0':'left','1':'right'}}),[])
    def test_evaluation_and_near_duplicates_excluded(self):
        s=dict(id='a',split='train',training_eligible=True)
        self.assertTrue(m.eligible(s,set()));self.assertFalse(m.eligible(s,{'a'}))
        self.assertFalse(m.eligible(dict(s,split='final'),set()))
        self.assertFalse(m.eligible(dict(s,training_eligible=False),set()))

if __name__=='__main__':unittest.main()
