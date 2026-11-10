"""Validate public-input selection, measured candidate geometry and quality gating.

Run unittest discovery; no model weights or live API needed. Tests guard against
invented candidates, labels leaking into messages, and fake missing pose points.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from mirrorframe.tool_recovery_v5 import parse_kind,pose_boxes,select,selected_tool


class RecoveryV5Tests(unittest.TestCase):
    def test_last_target_kind_and_negation_kept_for_visual_selection(self):
        self.assertEqual(parse_kind('左边的女子的没有握球拍的手属于其自身的左侧还是右侧？'),('hand','shoulder'))
        self.assertEqual(parse_kind('投手的抬起的脚中心位于双髋中点的画面左侧还是右侧？'),('foot','hip'))
        self.assertEqual(parse_kind('球员的背包下的肩膀属于其自身的左侧还是右侧？'),('shoulder','shoulder'))

    def test_boxes_enclose_real_confident_joints_only(self):
        pts=[[50.,50.] for _ in range(133)];scores=[.9]*133
        pts[13]=[20.,30.];pts[14]=[70.,80.]
        boxes=pose_boxes(pts,scores,'knee',[0,0,100,100],100,100)
        self.assertEqual(len(boxes),2);self.assertEqual(boxes[0]['joints'],[13])
        self.assertLess(boxes[0]['box'][0],20);self.assertGreater(boxes[0]['box'][2],20)
        scores[13]=.1;scores[14]=float('nan')
        self.assertEqual(pose_boxes(pts,scores,'knee',[0,0,100,100],100,100),[])

    def test_api_can_only_choose_existing_ids_and_receives_no_paths(self):
        with tempfile.TemporaryDirectory() as d:
            image=Path(d)/'secret_answer_left.jpg';Image.new('RGB',(20,20)).save(image)
            captured=[]
            def fake(cfg,payload,**kw):
                captured.append(payload);return dict(status='ok',value={'candidate_id':'C999','reason':'guess'})
            with patch('mirrorframe.tool_recovery_v5.api_json',fake):
                r=select({},image,'current question',image,['C001'])
            self.assertEqual(r['status'],'error');self.assertNotIn('secret_answer_left',str(captured))
            self.assertIn('current question',str(captured))

    def test_missing_pose_never_becomes_available(self):
        r=dict(candidates=[dict(id='C001',box=[1,1,5,5],owner_index=0)],owners=[dict(box=[0,0,20,20],raw_pose=None)],family='shoulder')
        self.assertEqual(selected_tool(r,'C999',(20,20))['status'],'unavailable')
        self.assertEqual(selected_tool(r,'C001',(20,20))['failure_kind'],'pose_missing')

class PublicationTests(unittest.TestCase):
    def test_full_denominator_and_rejected_review_fallback(self):
        import importlib.util,os
        from mirrorframe.io import write_json,write_jsonl,read_jsonl,sha256
        script=Path(__file__).resolve().parents[1]/'scripts/annotation/recover_pipeline_tools.py'
        spec=importlib.util.spec_from_file_location('recovery_publication_test',script);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();run=root/'run';run.mkdir()
            inputs=[dict(question_id=str(i)) for i in range(2600)]
            old=[dict(question_id=str(i),observation=dict(status='unavailable' if i<774 else 'ok',marker='original')) for i in range(2600)]
            write_jsonl(source/'inputs.jsonl',inputs);write_jsonl(source/'observations.jsonl',old);write_jsonl(source/'supervision.jsonl',[dict(private_label='untouched')])
            decisions=[dict(question_id=str(i),outcome='api_passed' if i==0 else 'api_reject') for i in range(774)]
            generated=[dict(question_id=str(i),tool={'status':'ok'},view={'image':'actual.png'}) for i in range(774)]
            write_jsonl(run/'decisions.jsonl',decisions);write_jsonl(run/'generated.jsonl',generated);write_json(run/'config.json',{})
            for phase,name in [('report','decisions.jsonl'),('render','generated.jsonl')]:write_json(run/(phase+'_status.json'),dict(status='complete',sha256=sha256(run/name)))
            mod.ROOT=source;cwd=os.getcwd()
            try:
                os.chdir(root);Path('data/annotations').mkdir(parents=True);mod.publish(run,dict(scope='full'))
                result=read_jsonl('data/annotations/pipeline_1k_tool_recovery_v5/observations.jsonl')
                self.assertEqual(len(result),2600);self.assertEqual(sum(r['observation']['status']=='ok' for r in result),1827)
                self.assertEqual(result[0]['observation']['quality_status'],'api_passed')
                self.assertEqual(result[1]['observation']['status'],'unavailable')
                self.assertEqual(result[774:],old[774:]);self.assertEqual(read_jsonl(source/'observations.jsonl'),old)
            finally:os.chdir(cwd)
