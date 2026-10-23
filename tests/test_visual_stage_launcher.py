"""Verify dependent evaluation skips and independent group continuation.

Usage: unittest discovery. Temporary mocked subprocesses prove worker GPU/path
isolation and real failure states without starting any model or modifying runs.
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('visual_stage_launcher',Path(__file__).resolve().parents[1]/'scripts/run_visual_sft_stage.py')
launcher=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(launcher)


class StageLauncherTest(unittest.TestCase):
    def test_failed_training_skips_its_evaluation_but_runs_other_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=dict(output=tmp,python='/python',dataset='/frozen/data',protocol='/frozen/protocol',
                questions='/questions',views='/views',resource_root='/readonly',
                workers=[dict(checkout='/worker0',gpu='GPU-assigned',groups=['V640','D640'])])
            calls=[]
            def execute(cmd,cwd,env,log):
                calls.append((cmd,cwd,env))
                return 2 if '--group' in cmd and cmd[cmd.index('--group')+1]=='V640' else 0
            with patch.object(launcher,'execute',side_effect=execute):
                result=launcher.worker(config,0)
            self.assertEqual(result['status'],'partial_failure')
            self.assertEqual(result['groups']['V640']['status'],'training_failed')
            self.assertEqual(result['groups']['D640']['status'],'complete')
            self.assertEqual(len(calls),3)
            for cmd,cwd,env in calls:
                self.assertEqual(cwd,'/worker0')
                self.assertEqual(env['PYTHONPATH'],'/worker0/src')
                self.assertIn('GPU-assigned',cmd)
                self.assertIn('/readonly',cmd)
            stored=json.loads((Path(tmp)/'worker_0.json').read_text())
            self.assertEqual(stored,result)
