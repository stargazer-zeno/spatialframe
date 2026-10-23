"""Verify frozen training exposure, initialization guards and raw weight audits.

Usage: unittest discovery. Synthetic rows and tiny CPU tensors exercise rejection
paths and saved-LoRA recomputation without loading the multimodal base or GPU.
"""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mirrorframe.visual_training import validate_rows,lr_factor,claim_gpu,verify
from mirrorframe.io import write_json,write_jsonl,sha256


class VisualTrainingTests(unittest.TestCase):
    def rows(self,repeat=False):
        records=[]
        for epoch in range(2 if repeat else 1):
            for pair in range(320):
                for frame in ('body','screen'):
                    for task in (0,1):
                        records.append(dict(question_id=f'{pair}_{frame}',pair_id=str(pair),
                            split='old_train',question='current question',accepted=True,
                            epoch=epoch,task=task,variant='C0' if task==0 else 'V2',
                            target={'semantic_answer':'left'},history=[dict(role='user',content=[
                                dict(type='image',image='pixels.png'),dict(type='text',text='current question')])]))
        return records

    def test_full_exposure_and_repeat_order(self):
        self.assertEqual(validate_rows(self.rows(),'V320'),160)
        self.assertEqual(validate_rows(self.rows(True),'V320-Repeat'),320)
        rows=self.rows(True)
        rows[1280],rows[1281]=rows[1281],rows[1280]
        with self.assertRaisesRegex(ValueError,'repeat'):validate_rows(rows,'V320-Repeat')

    def test_rejects_pending_split_target_and_view_contamination(self):
        for mutation in (dict(accepted=False),dict(split='new_eval'),dict(variant='V3'),
                         dict(target=dict(semantic_answer='left',body_identity='left')),
                         dict(history=[dict(role='assistant',content='paired answer')])):
            rows=self.rows();rows[0].update(mutation)
            with self.assertRaises(ValueError):validate_rows(rows,'V320')
        rows=self.rows();rows[-1]=copy.deepcopy(rows[-2])
        with self.assertRaises(ValueError):validate_rows(rows,'V320')

    def test_exact_frozen_lr_schedule(self):
        self.assertEqual(lr_factor(1,160,8),.125)
        self.assertEqual(lr_factor(8,160,8),1.)
        self.assertEqual(lr_factor(160,160,8),0.)
        self.assertEqual(sum(lr_factor(i,320,8)>0 for i in range(1,321)),319)

    def test_busy_gpu_process_fails_without_switching(self):
        with patch('mirrorframe.visual_training.subprocess.check_output',side_effect=[
                'GPU-test, 0, 0\n','GPU-test, 123, 1\n']):
            with self.assertRaisesRegex(RuntimeError,'compute process'):claim_gpu('GPU-test')

    def test_saved_adapter_recomputed_not_only_reported(self):
        import torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);(out/'adapter').mkdir()
            name='base_model.model.layer.lora_A.default.weight'
            tensor=torch.tensor([[1.,2.]])
            save_file({name.replace('.default',''):tensor},str(out/'adapter/adapter_model.safetensors'))
            digest=hashlib.sha256();digest.update(name.encode());digest.update(tensor.numpy().tobytes())
            rows=self.rows()[:8];steps=[]
            for i,row in enumerate(rows,1):
                steps.append(dict(micro_step=i,question_id=row['question_id'],pair_id=row['pair_id'],
                    epoch=row['epoch'],task=row['task'],variant=row['variant'],optimizer_step=i//8,
                    optimizer_updated=i==8,learning_rate=.0000125 if i==8 else None,
                    supervised_tokens=2,supervised_token_ids=[1,2],prefix_tokens=10,visual_tokens=4))
            write_jsonl(out/'examples.jsonl',rows);write_jsonl(out/'steps.jsonl',steps)
            write_json(out/'config.json',dict(protocol=dict(learning_rate=1e-4,warmup_steps=8),group='V320',smoke=True))
            write_json(out/'initialization.json',dict(trainable_parameter_order=[name]))
            write_json(out/'training.json',dict(micro_steps=8,optimizer_steps=1,supervised_tokens=16,
                input_tokens=80,visual_tokens=32,nonzero_lr_updates=1,initial_trainable_sha256='before',
                final_trainable_sha256=digest.hexdigest(),parameter_l1_change=3.,
                examples_sha256=sha256(out/'examples.jsonl'),steps_sha256=sha256(out/'steps.jsonl'),
                adapter_sha256={'adapter/adapter_model.safetensors':sha256(out/'adapter/adapter_model.safetensors')}))
            self.assertTrue(verify(out)['actual_saved_weights_verified'])
            steps[-1]['learning_rate']=0
            write_jsonl(out/'steps.jsonl',steps)
            summary=json.loads((out/'training.json').read_text());summary['steps_sha256']=sha256(out/'steps.jsonl')
            write_json(out/'training.json',summary)
            with self.assertRaisesRegex(ValueError,'wrong LR'):verify(out)


if __name__=='__main__':unittest.main()
