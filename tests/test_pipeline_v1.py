"""Single-V3 pipeline behavioral tests; run with unittest discovery.

Synthetic policies test dispatch and isolation; numeric tensors test GRPO's
clipping, group advantages and gradients, without claiming model validation.
"""
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from mirrorframe.pipeline_v1 import rollout,FORCED_PREFIX
from mirrorframe.pipeline_training import reward,advantages,objective
from mirrorframe.pipeline_resources import exact_key

class Fake:
    def __init__(self,texts):self.texts=iter(texts)
    def generate(self,history,budget,prefix=''):
        text=next(self.texts)
        return dict(text=prefix+text,generated_text=text,forced_prefix=prefix,
            input_tokens=10,generated_tokens=5,visual_tokens=4,elapsed_seconds=.1,
            generation_seconds=.09,peak_gpu_bytes=0)

class PipelineTests(unittest.TestCase):
    def test_direct_never_dispatches(self):
        def forbidden(*a):raise AssertionError('eager tool')
        r=rollout(Fake(['{"action":"answer","semantic_answer":"right"}']),'x','q','DYNAMIC',forbidden)
        self.assertEqual(r['tool_requests'],0)
        self.assertEqual(reward(r,'right'),1.)
    def test_actual_success_and_failure_context(self):
        for status in ['ok','unavailable']:
            calls=[]
            def tool(*args):
                calls.append(args)
                return dict(status=status,view_path='actual.png' if status=='ok' else None)
            r=rollout(Fake(['{"action":"locate"}','{"action":"answer","semantic_answer":"left"}']),'original.png','question','DYNAMIC',tool)
            self.assertEqual(calls,[('original.png','question')])
            history=r['turns'][-1]['history']
            self.assertEqual(history[0]['content'][0]['image'],'original.png')
            self.assertEqual(sum(x['type']=='image' for x in history[-1]['content']),int(status=='ok'))
            self.assertAlmostEqual(reward(r,'left'),.98)
    def test_forced_schema_does_not_force_side(self):
        for side in ['left','right','unknown']:
            r=rollout(Fake([side+'"}']),'x','q','C0_FORCED_ANSWER',None)
            self.assertEqual(r['semantic_answer'],side)
            self.assertEqual(r['turns'][0]['raw']['forced_prefix'],FORCED_PREFIX)
            self.assertEqual(r['control'],'external_forced')
    def test_invalid_and_second_call_not_rewarded(self):
        r=rollout(Fake(['{"action":"locate"}','{"action":"locate"}']),'x','q','DYNAMIC',lambda *a:dict(status='unavailable'))
        self.assertEqual(r['tool_requests'],1)
        self.assertEqual(reward(r,'left'),-.02)
    def test_exact_question_key(self):
        self.assertNotEqual(exact_key('img','q',{}),exact_key('img','q ',{}))
        self.assertNotEqual(exact_key('img','q',{}),exact_key('img2','q',{}))
    def test_grpo_zero_variance_and_gradient(self):
        import torch
        a,s=advantages([1.,1.,1.,1.]);self.assertEqual(a,[0.]*4);self.assertEqual(s,0.)
        a,s=advantages([1.,0.,1.,0.]);self.assertGreater(a[0],0);self.assertLess(a[1],0)
        current=torch.tensor([-.5,-.6],requires_grad=True);old=current.detach().clone()
        loss,kl,ratio=objective(current,old,old,1.)
        self.assertTrue(torch.equal(ratio,torch.ones(2)))
        self.assertTrue(torch.equal(kl,torch.zeros(2)))
        loss.mean().backward();self.assertTrue(torch.all(current.grad<0))
    def test_clipping_and_reference_penalty(self):
        import torch
        x=torch.tensor([1.],requires_grad=True);old=torch.tensor([0.])
        loss,kl,ratio=objective(x,old,old,1.,beta=0)
        self.assertAlmostEqual(float(loss),-1.2,places=5)
        loss.backward();self.assertEqual(float(x.grad),0)
        self.assertGreater(float(kl),0)
    def test_running_formal_is_incomplete_without_refreezing(self):
        from mirrorframe.pipeline_accept import final_acceptance
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'status.json').write_text(json.dumps(dict(status='running')))
            freeze=root/'formal_freeze.json';freeze.write_text('original frozen bytes')
            with patch('mirrorframe.pipeline_accept.ART',root),patch('mirrorframe.pipeline_accept.read_protocol',return_value={}):
                result=final_acceptance(root)
            self.assertEqual(result['status'],'not_complete')
            self.assertEqual(freeze.read_text(),'original frozen bytes')
    def test_smoke_cannot_refreeze_after_formal_launch(self):
        from mirrorframe.pipeline_accept import acceptance
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'launch_formal.json').write_text('{}')
            with patch('mirrorframe.pipeline_accept.ART',root),self.assertRaisesRegex(ValueError,'already launched'):
                acceptance(root,True)
    def test_compute_complete_with_missing_training_is_not_accepted(self):
        from mirrorframe.pipeline_accept import final_acceptance
        stages=['rl','sft','forced_V640','forced_Agent','evaluation_RL','evaluation_SFT','live_Agent','live_RL','live_SFT']
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'status.json').write_text(json.dumps(dict(status='compute_complete_acceptance_pending',completed=[dict(stage=s,exit_code=0) for s in stages])))
            with patch('mirrorframe.pipeline_accept.ART',root),patch('mirrorframe.pipeline_accept.read_protocol',return_value={}):
                result=final_acceptance(root)
            self.assertEqual(result['status'],'not_complete')
            self.assertIn(str(root/'rl/training.json'),result['missing'])
    def test_live_duplicate_mode_and_wrong_order_rejected(self):
        from mirrorframe.pipeline_report import completed
        from mirrorframe.io import sha256
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'inputs.jsonl').write_text(json.dumps(dict(question_id='q'))+'\n')
            (root/'raw.jsonl').write_text(''.join(json.dumps(dict(question_id='q',mode='FIXED'))+'\n' for _ in range(2)))
            (root/'status.json').write_text(json.dumps(dict(status='complete',completed=2,raw_sha256=sha256(root/'raw.jsonl'))))
            (root/'config.json').write_text(json.dumps(dict(action='live',expected_records=2,modes=['FIXED','DYNAMIC'])))
            with patch('mirrorframe.pipeline_report.ART',root),patch('mirrorframe.pipeline_report.read_protocol',return_value=dict(live_ids=['q'])),self.assertRaisesRegex(ValueError,'order'):
                completed(root)

if __name__=='__main__':unittest.main()
