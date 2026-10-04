"""Test paired overlay effects and rejection of incomplete or altered input records.

Usage: unittest discovery. Synthetic raw outputs and frozen input manifests feed
the report loader/statistics; tests write only temporary files and run no model.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mirrorframe.io import read_jsonl, write_json, write_jsonl, sha256
from mirrorframe.overlay_diagnostic import ROOT, GROUPS
from mirrorframe.overlay_report import pair_transition, load, page, sensitivity_answer
from mirrorframe.paired_diagnostic import DATA, model_input, select


class OverlayReportTests(unittest.TestCase):
    def test_posthoc_fence_check_never_relaxes_primary_parser(self):
        from mirrorframe.paired_diagnostic import parse
        fenced='```json\n{"semantic_answer":"left"}\n```'
        self.assertEqual(sensitivity_answer(fenced),'left')
        self.assertIsNone(parse(fenced)[0])
        for text in ('explanation '+fenced, fenced+' extra',
                     '```json\n{"semantic_answer":"left","semantic_answer":"right"}\n```',
                     '```json\n{"semantic_answer":"left","extra":1}\n```'):
            self.assertIsNone(sensitivity_answer(text))

    def test_cpu_registration_and_source_must_match(self):
        protocol=json.loads((ROOT/'protocol.json').read_text())
        cpu=json.loads((ROOT/'cpu_protocol.json').read_text())
        with tempfile.TemporaryDirectory() as folder, patch('mirrorframe.overlay_report.verify'):
            run=Path(folder)
            config=dict(protocol=protocol,protocol_sha256=sha256(ROOT/'protocol.json'),
                        execution_backend='cpu',cpu_protocol=cpu,cpu_protocol_sha256='wrong')
            write_json(run/'config.json',config)
            with self.assertRaisesRegex(ValueError,'CPU backend registration'):
                load(run)
            config['cpu_protocol_sha256']=sha256(ROOT/'cpu_protocol.json')
            write_json(run/'config.json',config)
            (run/'source_snapshot').mkdir()
            (run/'source_snapshot'/'overlay_cpu.py').write_text('changed source')
            with self.assertRaisesRegex(ValueError,'CPU source snapshot'):
                load(run)

    def test_pair_effect_is_not_question_effect(self):
        gold=[dict(sample_id=f'{p}_{f}',pair_id=p,source_group=p,frame=f) for p in ('p','q') for f in ('body','screen')]
        before=[dict(sample_id=r['sample_id'],correct=c) for r,c in zip(gold,[1,0,0,1])]
        after=[dict(sample_id=r['sample_id'],correct=c) for r,c in zip(gold,[1,1,0,0])]
        self.assertEqual(sum(x['correct'] for x in before),sum(x['correct'] for x in after))
        result=pair_transition(gold,before,after)
        self.assertEqual(result['net_accuracy_change'],.5)
        self.assertEqual(result['wrong_to_right'],1)
        self.assertEqual(result['right_to_wrong'],0)
        self.assertEqual(result['net_change_ci95'],[0,1])

    def test_loader_checks_actual_images_prompts_and_complete_groups(self):
        protocol=json.loads((ROOT/'protocol.json').read_text())
        inputs=json.loads((ROOT/'inputs.json').read_text())['samples']
        rows=read_jsonl(DATA)
        with tempfile.TemporaryDirectory() as folder, patch('mirrorframe.overlay_report.verify'):
            run=Path(folder)
            write_json(run/'config.json',dict(protocol=protocol,protocol_sha256=sha256(ROOT/'protocol.json')))
            write_json(run/'status.json',dict(status='complete',smoke_records=36,dev_records=576))
            for split in ('smoke','dev'):
                for g,spec in GROUPS.items():
                    records=[]
                    for row in select(rows,split):
                        sid=row['sample_id']
                        records.append(dict(sample_id=sid,group=g,model_input=model_input(row,spec['text']),
                            prompt_sha256=inputs[sid]['groups'][g]['prompt_sha256'],
                            image_sha256=inputs[sid]['images'][spec['image']]['sha256'],
                            raw=dict(text='{"semantic_answer":"unknown"}'),reason=None))
                    write_jsonl(run/f'{split}_{g}.jsonl',records)
            records,_=load(run)
            self.assertEqual(sum(len(r) for r in records.values()),576)
            original=records['VD']
            changed=[dict(r) for r in original]
            changed[0]['image_sha256']='wrong_image'
            write_jsonl(run/'dev_VD.jsonl',changed)
            with self.assertRaisesRegex(ValueError,'wrong image'):
                load(run)
            write_jsonl(run/'dev_VD.jsonl',original[:-1])
            with self.assertRaisesRegex(ValueError,'prediction IDs'):
                load(run)
            write_jsonl(run/'dev_VD.jsonl',original)
            changed=[dict(r) for r in original]
            changed[0]['prompt_sha256']='changed_prompt'
            write_jsonl(run/'dev_VD.jsonl',changed)
            with self.assertRaisesRegex(ValueError,'wrong prompt'):
                load(run)


if __name__=='__main__':
    unittest.main()
