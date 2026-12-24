"""Validate selective-V3 isolation, dispatch, supervision and cost invariants.

Run with unittest discovery; synthetic policies test failures without claiming
real tool/inference evidence. Actual GPU smoke is recorded separately.
"""
import json
from pathlib import Path
import tempfile
import unittest
from mirrorframe.visual_agent_dialogue import first_turn,tool_history,evaluate_one,answer,weights
from mirrorframe.trajectory_dialogue import parse_action,masked_batch
from mirrorframe.visual_agent_training import validate


class Fake:
    def __init__(self,texts):self.texts=iter(texts);self.requests=[]
    def generate(self,h,budget):
        self.requests.append((h,budget))
        return dict(text=next(self.texts),input_tokens=123,generated_tokens=12,visual_tokens=64,
                    elapsed_seconds=.1,generation_seconds=.05,peak_gpu_bytes=100)


class VisualAgentTests(unittest.TestCase):
    def test_strict_actions(self):
        for s in ('[]','```json\n{"action":"locate"}\n```','{"action":"locate","action":"answer"}',
                  '{"action":"answer","semantic_answer":"left","extra":1}'):
            self.assertIsNone(parse_action(s)[0])
        self.assertIsNone(answer('{"action":"locate"}')[0])
    def test_direct_never_dispatches(self):
        def bad(*args):raise AssertionError('tool invoked')
        for mode in ('C0','DYNAMIC'):
            r=evaluate_one(Fake(['{"action":"answer","semantic_answer":"right"}']),'original','question',mode,bad)
            self.assertEqual(r['semantic_answer'],'right');self.assertEqual(r['tool_requests'],0)
    def test_forbidden_c0_call_is_error(self):
        r=evaluate_one(Fake(['{"action":"locate"}']),'original','question','C0',lambda *x:None)
        self.assertEqual(r['reason'],'invalid_final_action');self.assertEqual(r['tool_requests'],0)
    def test_fixed_dynamic_history_equal_and_budget(self):
        tool=dict(status='ok',view_path='real-V3')
        a=Fake(['{"action":"answer","semantic_answer":"left"}'])
        b=Fake([' {"action": "locate"} ','{"action":"answer","semantic_answer":"left"}'])
        fixed=evaluate_one(a,'original','q','FIXED',lambda *x:tool)
        dynamic=evaluate_one(b,'original','q','DYNAMIC',lambda *x:tool)
        self.assertEqual(a.requests[0][0],b.requests[1][0]);self.assertEqual(b.requests[0][1],32)
        self.assertEqual(b.requests[1][1],244);self.assertEqual(dynamic['cost']['image_encodings'],3)
        self.assertEqual(fixed['cost']['image_encodings'],2)
        self.assertEqual(dynamic['cost']['generated_tokens'],24)
    def test_unavailable_keeps_original_and_counts_request(self):
        tool=dict(status='unavailable',view_path='should-not-be-read',coordinates='gold',body_identity='left')
        p=Fake(['{"action":"locate"}','{"action":"answer","semantic_answer":"unknown"}'])
        r=evaluate_one(p,'original','q','DYNAMIC',lambda *x:tool)
        text=json.dumps(r['turns'][-1]['history'])
        self.assertNotIn('should-not-be-read',text);self.assertNotIn('body_identity',text)
        self.assertIn('unavailable',text);self.assertEqual(r['tool_requests'],1)
        self.assertEqual(r['cost']['image_encodings'],2)
    def test_no_second_tool(self):
        calls=[]
        def provider(*args):calls.append(args);return dict(status='unavailable')
        r=evaluate_one(Fake(['{"action":"locate"}','{"action":"locate"}']),'a','q','DYNAMIC',provider)
        self.assertEqual(len(calls),1);self.assertIsNone(r['semantic_answer'])
    def test_invalid_decision_not_repaired(self):
        r=evaluate_one(Fake(['left']),'a','q','DYNAMIC',lambda *x:self.fail())
        self.assertIsNone(r['semantic_answer']);self.assertEqual(r['tool_requests'],0)
    def test_minimal_tool_text(self):
        h=tool_history('image','q',dict(status='ok',view_path='overlay',observations={'target_box':[1,2,3,4]},gold='left'))
        text=h[-1]['content'][-1]['text']
        self.assertNotIn('target_box',text);self.assertNotIn('gold',text);self.assertEqual(h[1]['content'],'{"action":"locate"}')
    def test_weights_normalized(self):
        for nc in (0,1,50,640,1280):
            w=weights(nc,1280-nc)
            self.assertAlmostEqual(nc*w['call']+(1280-nc)*w['direct'],1280)
            self.assertLessEqual(w['call_raw'],4);self.assertEqual(w['tool_answer'],1)
        self.assertEqual(weights(0,1280)['direct'],1)
    def test_eval_split_rejected(self):
        rows=[dict(question_id=str(i),task=task,split='old_dev',weight=1,history=[],target={})
              for i in range(1280) for task in ('decision','tool_answer')]
        with self.assertRaises(ValueError):validate(rows)
    def test_real_processor_masks_history(self):
        from transformers import AutoProcessor
        from PIL import Image
        import torch
        import os
        from mirrorframe.model_paths import resolve_model_path
        path = resolve_model_path(os.environ.get('SPATIALFRAME_MODEL_DIR') or '/root/nas/model/Qwen3.5-4B')
        processor=AutoProcessor.from_pretrained(path,local_files_only=True)
        processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'original.png';q=Path(temp)/'v3.png'
            Image.new('RGB',(64,64),'black').save(p);Image.new('RGB',(64,64),'red').save(q)
            h=tool_history(p,'判断当前问题',dict(status='ok',view_path=str(q)))
            batch,meta=masked_batch(processor,h,dict(action='answer',semantic_answer='right'))
            prefix=meta['prefix_tokens'];labels=batch['labels'][0]
            self.assertTrue(torch.all(labels[:prefix]==-100))
            self.assertEqual(batch['image_grid_thw'].shape[0],2)
            text=processor.tokenizer.decode(labels[prefix:]);self.assertIn('<|im_end|>',text)
            self.assertNotIn('locate',text)
            self.assertEqual(h[1]['content'],'{"action":"locate"}')
            self.assertGreater(float(batch['pixel_values'].std()),0)


if __name__=='__main__':unittest.main()
