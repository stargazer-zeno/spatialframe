"""Prevent stale tool reuse when repaired labels change a question's referent."""
import importlib.util
from pathlib import Path
import unittest
spec=importlib.util.spec_from_file_location('assembly',Path(__file__).resolve().parents[1]/'scripts/annotation/assemble_full_repair.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class AssemblyTests(unittest.TestCase):
    def test_overlay_cannot_retarget_question(self):
        row=dict(id='s',image_sha256='im',category='animal',options=['left','right'],question='')
        packet=dict(row,question='frozen generated question')
        ann=dict(id='s',question=packet['question'],evidence_verified=False)
        m.verify_label_identity(row,packet,ann,dict(question=packet['question']))
        with self.assertRaises(AssertionError):m.verify_label_identity(row,packet,dict(ann,question='easier question'),dict(question=packet['question']))
        with self.assertRaises(AssertionError):m.verify_label_identity(row,dict(packet,image_sha256='other'),ann,dict(question=packet['question']))
    def test_generated_question_requires_bound_prior_source(self):
        row=dict(id='s',image_sha256='im',category='human',options=[],question='')
        packet=dict(row,question='previous repair generated question')
        ann=dict(id='s',question=packet['question'],evidence_verified=False)
        original=dict(question='')
        with self.assertRaises(AssertionError):
            m.verify_label_identity(row,packet,ann,original)
        m.verify_label_identity(row,packet,ann,original,dict(question=packet['question']))
        with self.assertRaises(AssertionError):
            m.verify_label_identity(row,packet,ann,original,dict(question='different question'))
        with self.assertRaises(AssertionError):
            m.verify_label_identity(dict(row,question='original question'),packet,ann,original,dict(question=packet['question']))
    def test_tool_overlay_is_bound_to_exact_request(self):
        p=dict(id='q',question='raised arm',image_sha256='im');q=dict(question_id='q',question=p['question'],image_sha256='im')
        r=dict(question_id='q',status='unavailable',input_identity=q)
        self.assertTrue(m.tool_overlay_identity(q,p,r))
        self.assertFalse(m.tool_overlay_identity(dict(q,question='lowered arm'),p,r))
        with self.assertRaises(AssertionError):m.tool_overlay_identity(q,p,dict(r,input_identity=dict(q,image_sha256='other')))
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
