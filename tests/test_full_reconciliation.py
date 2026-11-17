"""Regression checks for inherited tool-failure sentinels; no network/model calls.

Run unittest discovery. Exercises correction overlay's success/failure semantics.
"""
import importlib.util
from pathlib import Path
import unittest
s=importlib.util.spec_from_file_location('reconcile_full_tools',Path(__file__).parents[1]/'scripts/annotation/reconcile_full_tools.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


class ReconciliationTests(unittest.TestCase):
    def test_success_does_not_inherit_missing_candidate(self):
        r={'status':'ok','image':'view.png'};out=m.finish_record(r)
        self.assertIsNone(out['failure']);self.assertNotIn('failure',r)
    def test_real_rejection_is_not_upgraded(self):
        r={'status':'unavailable','failure':'audit_rejected_or_uncertain'}
        self.assertEqual(m.finish_record(r),r)
    def test_api_error_or_false_flags_never_pass_audit(self):
        a={'status':'error','value':{'verdict':'pass','owner_ok':True,'target_ok':True,'anchors_ok':True}}
        self.assertFalse(m.audit_pass(a));a['status']='ok';self.assertTrue(m.audit_pass(a));a['value']['target_ok']=False;self.assertFalse(m.audit_pass(a))
