"""Check immutable raw projection, exact histories and failed-tool cost audits.

Usage: unittest discovery. Temporary image bytes and scripted model replies test
report integrity only, never inference accuracy or real experimental outcomes.
"""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from mirrorframe.io import sha256
from mirrorframe.trajectory_policy import evaluate_one
from mirrorframe.trajectory_report import audit_record,project,cost,analyze


class Policy:
    def __init__(self):self.index=0
    def generate(self,history,budget):
        text='{"action":"locate"}' if self.index==0 else json.dumps(dict(semantic_answer='left',
            state=dict(frame='body',body_identity='right',target_box=None,owner_box=None)))
        self.index+=1
        return dict(text=text,generated_tokens=10,input_tokens=100,visual_tokens=20,
                    elapsed_seconds=2.,generation_seconds=1.,peak_gpu_bytes=1000)


class TrajectoryReportTests(unittest.TestCase):
    def record(self,image):
        item=dict(sample_id='x',image=str(image),question='人的手属于其自身的左侧还是右侧？')
        tool=dict(status='unavailable',observations={},tool_calls=2,elapsed_seconds=5.)
        row=dict(sample_id='x',group='DYNAMIC',reused_from=None,
                 **evaluate_one(Policy(),item,'DYNAMIC',lambda:tool),image_sha256={str(image):sha256(image)})
        return row,item,tool

    def test_projection_does_not_repair_state_or_modify_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            image=Path(tmp)/'image';image.write_bytes(b'test')
            row,_,_=self.record(image);before=copy.deepcopy(row);result=project([row])
            self.assertEqual(row,before)
            self.assertEqual(json.loads(result[0]['raw']['text']),{'semantic_answer':'left'})
            self.assertEqual(result[0]['raw']['generated_tokens'],20)
            self.assertEqual(result[0]['raw']['elapsed_seconds'],4.)

    def test_histories_and_failure_cost_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            image=Path(tmp)/'image';image.write_bytes(b'test')
            row,item,tool=self.record(image)
            self.assertEqual(audit_record(row,item,tool),('left',None))
            self.assertEqual(cost([row])['component_seconds'],9.)
            self.assertEqual(cost([row])['failed_tool_questions'],1)
            altered=copy.deepcopy(row);altered['tool_calls']=0
            with self.assertRaisesRegex(ValueError,'call cost'):audit_record(altered,item,tool)
            altered=copy.deepcopy(row);altered['turns'][0]['history'][0]['content'][1]['text']+=' GOLD'
            with self.assertRaisesRegex(ValueError,'history'):audit_record(altered,item,tool)

    def test_independent_parser_rejects_duplicate_and_invalid_state(self):
        path=Path(__file__).resolve().parents[1]/'scripts/check_trajectory_results.py'
        spec=importlib.util.spec_from_file_location('trajectory_independent_audit',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertIsNone(module.semantic('{"semantic_answer":"left","semantic_answer":"left"}'))
        self.assertIsNone(module.semantic('{"state":{},"semantic_answer":"left"}',state=True))
        text=json.dumps(dict(state=dict(frame='body',body_identity='right',target_box=None,owner_box=None),semantic_answer='left'))
        self.assertEqual(module.semantic(text,state=True),'left')

    def test_independent_recount_catches_corrupt_summary(self):
        path=Path(__file__).resolve().parents[1]/'scripts/check_trajectory_results.py'
        spec=importlib.util.spec_from_file_location('trajectory_independent_summary',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            image=Path(tmp)/'image';image.write_bytes(b'test')
            gold=[];predictions={g:[] for g in ('C0','ST','FIXED','DYNAMIC')};tools={}
            for side in ('left','right'):
                for frame in ('body','screen'):
                    sid=side+'_'+frame
                    gold.append(dict(sample_id=sid,pair_id=side,source_group=side,frame=frame,semantic_answer=side))
                    item=dict(sample_id=sid,image=str(image),question='人的手属于其自身的左侧还是右侧？')
                    tools[sid]=dict(status='unavailable',observations={},tool_calls=2,elapsed_seconds=5.)
                    for group in predictions:
                        row=dict(sample_id=sid,group=group,reused_from=None,
                                 **evaluate_one(Policy(),item,group,lambda:tools[sid]))
                        predictions[group].append(row)
            report=analyze(gold,predictions)
            indexed={g:{r['sample_id']:r for r in rows} for g,rows in predictions.items()}
            result=module.check_subset(gold,indexed,report,tools)
            self.assertEqual(result['DYNAMIC']['correct'],2)
            report['groups']['DYNAMIC']['pair_accuracy']=1.
            with self.assertRaisesRegex(ValueError,'pair_accuracy'):
                module.check_subset(gold,indexed,report,tools)
