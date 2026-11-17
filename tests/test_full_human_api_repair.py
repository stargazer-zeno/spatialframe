"""Real candidate membership and independent visual-audit acceptance checks."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('api',Path(__file__).resolve().parents[1]/'scripts/annotation/run_full_human_tool_repairs.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class HumanApiTests(unittest.TestCase):
    def test_predecessor_requires_completion_and_writer_exit(self):
        predecessor=Path('/tmp/predecessor')
        status=dict(status='running',host=m.socket.gethostname(),pid=123)
        with patch.object(m,'read',return_value=status),patch.object(Path,'read_bytes',return_value=b'python repair_full_annotations.py --out /tmp/predecessor'):
            self.assertEqual(m.predecessor_state(predecessor),'waiting_for_active_predecessor')
            status['status']='complete'
            self.assertEqual(m.predecessor_state(predecessor),'waiting_for_exit')
        with patch.object(m,'read',return_value=status),patch.object(Path,'read_bytes',side_effect=FileNotFoundError):
            self.assertEqual(m.predecessor_state(predecessor),'ready')
            status['status']='running'
            with self.assertRaises(RuntimeError):m.predecessor_state(predecessor)
    def test_remote_status_not_assumed_terminal(self):
        with patch.object(m,'read',return_value=dict(status='complete',host='other-host',pid=123)):
            with self.assertRaises(AssertionError):m.predecessor_state(Path('/tmp/predecessor'))
    def test_selection_cannot_invent_id(self):
        cs=[{'id':'C001'}]
        self.assertTrue(m.valid_selection({'candidate_id':'C001'},cs));self.assertTrue(m.valid_selection({'candidate_id':None},cs))
        for v in [[],None,'invalid',{},{'candidate_id':'null'},{'candidate_id':'C999'},{'candidate_id':1}]:self.assertFalse(m.valid_selection(v,cs))
    def test_all_audit_fields_required(self):
        v=dict(verdict='pass',owner_ok=True,target_ok=True,anchors_ok=True)
        self.assertTrue(m.audited(v))
        self.assertFalse(m.audited(dict(v,target_ok=False)));self.assertFalse(m.audited(dict(v,verdict='uncertain')))
        del v['anchors_ok'];self.assertFalse(m.audited(v))
        self.assertFalse(m.audited([]));self.assertFalse(m.audited(None))

if __name__=='__main__':unittest.main()
