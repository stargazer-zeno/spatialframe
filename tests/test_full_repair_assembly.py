"""Prevent stale tool reuse when repaired labels change a question's referent."""
import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('assembly',Path(__file__).resolve().parents[1]/'scripts/annotation/assemble_full_repair.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class AssemblyTests(unittest.TestCase):
    def test_nested_historical_status_preserved(self):
        q=dict(question_id='q',question='x',image_sha256='a',image='/tmp/original.jpg')
        r=dict(q,observation=dict(status='unavailable',tool=dict(status='ok'),view=dict(image='/tmp/old.jpg'),v8_recovery_failure='api_uncertain'))
        out=m.historical_observation(r,q)
        self.assertEqual(out['status'],'unavailable');self.assertEqual(out['image'],q['image'])
        self.assertEqual(out['failure'],'api_uncertain');self.assertEqual(out['historical_record'],r)
    def test_legacy_cache_replay_view_path(self):
        q=dict(question_id='q',question='x',image_sha256='a',image='/tmp/original.jpg')
        r=dict(q,observation=dict(status='ok',view_path='/tmp/replayed.png'))
        self.assertEqual(m.historical_observation(r,q)['image'],'/tmp/replayed.png')
    def test_legacy_question_mismatch_rejected(self):
        q=dict(question_id='q',question='x',image_sha256='a',image='/tmp/original.jpg')
        r=dict(q,question='y',observation=dict(status='ok',image='/tmp/tool.jpg'))
        with self.assertRaises(AssertionError):m.historical_observation(r,q)
    def test_id_alone_is_not_identity(self):
        old=dict(question_id='same',question='raised hand',image_sha256='a')
        new=dict(old,question='lowered hand')
        self.assertEqual(m.select_observation(new,old,{'status':'ok'}),(None,'changed_or_new_question'))
    def test_image_change_rejects_reuse(self):
        q=dict(question_id='q',question='x',image_sha256='a')
        self.assertIsNone(m.select_observation(q,dict(q,image_sha256='b'),{'status':'ok'})[0])
    def test_real_failure_preserved(self):
        q=dict(question_id='q',question='x',image_sha256='a');o=dict(status='unavailable',failure='audit_reject')
        self.assertEqual(m.select_observation(q,q,o),(o,None))
    def test_new_question_needs_actual_execution(self):
        q=dict(question_id='q',question='x',image_sha256='a')
        self.assertEqual(m.select_observation(q,None,None),(None,'missing_observation'))

if __name__=='__main__':unittest.main()
