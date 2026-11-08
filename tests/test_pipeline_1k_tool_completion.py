"""Check frozen tool completion identity guards and public-input isolation.

Run via unittest discovery; synthetic records only, no model execution.
"""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from mirrorframe.io import sha256
spec=importlib.util.spec_from_file_location('tool_completion',Path(__file__).parents[1]/'scripts/annotation/complete_pipeline_1k_tools.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ToolCompletionTests(unittest.TestCase):
    def row(self,id):return dict(question_id=id,question_version='v',image_sha256='pixels',image='image.png',question='where?',answer='SECRET',owner_box=[1,2,3,4])
    def test_new_input_does_not_carry_supervision(self):
        missing,reused=m.partition([self.row('a'),self.row('b')],[self.row('a'),self.row('obsolete')])
        self.assertEqual(reused,['a']);self.assertEqual(set(missing[0]),set(m.PUBLIC))
        self.assertNotIn('answer',missing[0]);self.assertNotIn('owner_box',missing[0])
    def test_changed_question_and_duplicate_ids_rejected(self):
        old=self.row('a');new=dict(old,question='different')
        with self.assertRaises(ValueError):m.partition([new],[old])
        with self.assertRaises(ValueError):m.partition([old],[old,old])
        with self.assertRaises(ValueError):m.partition([old,old],[])
    def test_success_requires_actual_unchanged_view(self):
        with self.assertRaises(ValueError):m.check_view(dict(observation=dict(status='ok')))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'view';p.write_bytes(b'original');r=dict(observation=dict(status='ok',view=dict(image=str(p),image_sha256=sha256(p))))
            m.check_view(r);p.write_bytes(b'changed')
            with self.assertRaises(ValueError):m.check_view(r)
