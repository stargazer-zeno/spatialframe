"""Check bounded GPU readiness and refusal to reuse incomplete dependencies.

Run through unittest discovery. Mocked resource checks do not reserve GPUs or
retry science; the real continuation reuses only completed immutable stages.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('agent_continuation',Path(__file__).resolve().parents[1]/'scripts/continue_visual_agent_evaluation.py')
MOD=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(MOD)


class AgentContinuationTests(unittest.TestCase):
    def test_readiness_stops_at_bound(self):
        with patch.object(MOD,'claim_gpu',side_effect=RuntimeError('busy')),patch.object(MOD.time,'monotonic',side_effect=[0,60,60]),patch.object(MOD.time,'sleep') as sleep:
            with self.assertRaisesRegex(RuntimeError,'within60s'):MOD.readiness('GPU-test')
            sleep.assert_not_called()
    def test_ready_after_brief_wait(self):
        with patch.object(MOD,'claim_gpu',side_effect=[RuntimeError('busy'),{'uuid':'GPU-test'}]),patch.object(MOD.time,'monotonic',side_effect=[0,0,0,2]),patch.object(MOD.time,'sleep') as sleep:
            r=MOD.readiness('GPU-test');self.assertEqual(r['status'],'available');self.assertEqual(r['wait_seconds'],2)
            self.assertEqual(len(r['attempts']),1);sleep.assert_called_once_with(2)
    def test_incomplete_training_cannot_continue(self):
        with tempfile.TemporaryDirectory() as temp:
            Path(temp,'status.json').write_text(json.dumps({'completed':[{'stage':'smoke','exit_code':0}]}))
            with self.assertRaisesRegex(ValueError,'six dependency'):MOD.complete_dependencies(temp)


if __name__=='__main__':unittest.main()
