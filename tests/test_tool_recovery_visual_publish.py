"""Check assistant withdrawals preserve source labels and cannot remove old successes.

Run via unittest discovery. Synthetic records only; no API or actual dataset writes.
"""
import importlib.util
from pathlib import Path
import unittest
s=importlib.util.spec_from_file_location('visual_publish',Path(__file__).resolve().parents[1]/'scripts/annotation/publish_tool_recovery_reviewed.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


class VisualPublishTests(unittest.TestCase):
    def test_withdrawal_is_fallback_preserving_other_rows(self):
        old={'a':{'observation':{'status':'unavailable','failure_kind':'old'}}}
        rows=[{'question_id':'a','label':'unchanged','observation':{'status':'ok','tool':'bad'}},{'question_id':'b','observation':{'status':'ok'}}]
        review={'a':{'note':'wrong target','view':{'image_sha256':'abc'}}}
        result=m.withdraw(rows,old,review)
        self.assertEqual(result[0]['observation']['status'],'unavailable');self.assertEqual(result[0]['label'],'unchanged')
        self.assertEqual(result[1],rows[1]);self.assertEqual(rows[0]['observation']['status'],'ok')
        old['a']['observation']['status']='ok'
        with self.assertRaises(AssertionError):m.withdraw(rows,old,review)
