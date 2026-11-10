"""Technical compensation must preserve semantic rejections and all prior successes.

Unittest with synthetic complete manifests only; no API/model calls. Covers frame
mapping, eligibility independent of correctness, and immutable baseline publishing.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256

DIRECTORY=Path(__file__).resolve().parents[1]/'scripts/annotation'
sys.path.insert(0,str(DIRECTORY))
import repair_tool_recovery_technical_failures as repair
import finalize_tool_recovery_v7 as finalizer
sys.path.pop(0)

class CompletionTests(unittest.TestCase):
    def test_controller_retries_partial_status_and_preserves_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'audit_status.json').write_text('{}')
            with patch.object(Path, 'read_text', side_effect=['', '{"status":"failed"}']), patch.object(finalizer.time, 'sleep'):
                self.assertEqual(finalizer.read_states(root), [{'status':'failed'}])
            with patch.object(Path, 'read_text', return_value=''), patch.object(finalizer.time, 'sleep'):
                with self.assertRaises(json.JSONDecodeError):
                    finalizer.read_states(root)

    def test_only_technical_errors_are_eligible(self):
        ok={'result':{'status':'ok'}};err={'result':{'status':'error'}}
        self.assertIsNone(repair.eligible(ok,ok,{'result':{'status':'ok','value':{'verdict':'reject'}}}))
        self.assertIsNone(repair.eligible(ok,{'result':{'status':'ok','value':{'candidate_id':None}}},None))
        self.assertEqual(repair.eligible(err,ok,None),'localization_error')
        self.assertEqual(repair.eligible(ok,err,None),'selection_error')
        self.assertEqual(repair.eligible(ok,ok,err),'audit_error')

    def test_square_mapping_does_not_guess_invalid_units(self):
        transform={'original_size':[200,400],'resized_size':[500,1000],'padding':[250,0]}
        v=dict(supported=True,owner_box=[350,100,650,900],reason='person')
        self.assertEqual(repair.map_owner(v,transform),[40,40,160,360])
        for box in ([0,100,200,900],[350,100,650,1400],[350,100,float('nan'),900]):
            with self.assertRaises(ValueError):repair.map_owner(dict(v,owner_box=box),transform)

    def test_publish_only_adds_passed_technical_repairs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);parent=root/'parent';parent.mkdir();run=root/'run';run.mkdir()
            directory=root/'data/annotations/pipeline_1k_tool_recovery_v7_api_pose';directory.mkdir(parents=True)
            old=[dict(question_id=str(i),observation=dict(status='ok' if i>=774 or i==3 else 'unavailable',marker='frozen')) for i in range(2600)]
            write_jsonl(directory/'observations.jsonl',old);write_json(directory/'manifest.json',dict(observations_sha256=sha256(directory/'observations.jsonl'),api_passed_recoveries=1,remaining_unavailable=773))
            repairs=[dict(question_id='0',outcome='api_passed',generated=dict(tool={'status':'ok'},view={'image':'actual.png'}),audit=dict(status='ok',value={'verdict':'pass'})),dict(question_id='1',outcome='api_reject')]
            write_json(run/'config.json',{'version':'test'});write_jsonl(run/'repairs.jsonl',repairs);write_json(run/'run_status.json',dict(status='complete',sha256=sha256(run/'repairs.jsonl')))
            cwd=os.getcwd()
            try:
                os.chdir(root);repair.publish(run,dict(base=str(parent),eligible=2))
                actual=read_jsonl('data/annotations/pipeline_1k_tool_recovery_v7_completed/observations.jsonl')
                self.assertEqual(len(actual),2600);self.assertEqual(sum(x['observation']['status']=='ok' for x in actual),1828)
                self.assertEqual(actual[2:],old[2:]);self.assertEqual(read_jsonl(directory/'observations.jsonl'),old)
                self.assertEqual(actual[1]['observation']['status'],'unavailable')
            finally:os.chdir(cwd)
