#!/usr/bin/env python
"""CPU-only processor preflight for frozen relational probe public inputs.

Usage: PYTHONPATH=src python scripts/check_relational_probe_inputs.py --output JSON.
Reads frozen originals and historical V3 pixels; encodes all direct/grounding/V3
histories with the real processor, without loading model weights or predicting.
Writes token/grid summaries. New BOX/CROP pixels remain unverified until run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

from PIL import Image
from mirrorframe.agent_teacher_v2 import read_protocol
from mirrorframe.io import read_jsonl, sha256, write_json
from mirrorframe.pipeline_v1 import Policy, FORCED_PREFIX
from mirrorframe.relational_grounding import canvas, grounding_history, referent
from mirrorframe.relational_tool_probe import ART, ROOT, history


def check(output):
    import torch
    from transformers import AutoProcessor
    output=Path(output)
    if output.exists():raise FileExistsError('preserve previous preflight')
    torch.set_num_threads(4);started=time.monotonic();p=read_protocol()
    frozen=json.loads((ART/'protocol.json').read_text())
    for name,digest in frozen['files'].items():
        if sha256(ART/name)!=digest:raise ValueError('frozen input changed')
    for name,digest in frozen['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/name)!=digest:raise ValueError('frozen source changed')
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    policy=Policy(None,processor)
    items=read_jsonl(ART/'smoke.jsonl')+read_jsonl(ART/'selection.jsonl')
    bindings={r['question_id']:r['old_tool'] for r in read_jsonl(ART/'bindings.jsonl')}
    ground_seen=set();images_seen=set();records=[]
    with tempfile.TemporaryDirectory(prefix='spatialframe-relational-preflight-') as tmp:
        for item in items:
            if item['image'] not in images_seen:
                if sha256(item['image'])!=item['image_sha256']:raise ValueError('original changed')
                images_seen.add(item['image'])
            jobs=[(arm,history(item,arm),FORCED_PREFIX) for arm in ('OLD_D','D')]
            key=(item['image_sha256'],referent(item['question']))
            if key not in ground_seen:
                jobs.append(('grounding',grounding_history(item['image'],item['question']),''));ground_seen.add(key)
            old=bindings[item['question_id']];view=None
            if old['status']=='ok':
                if sha256(old['view_path'])!=old['view_sha256']:raise ValueError('historical view changed')
                view=Path(tmp)/'V3.png'
                with Image.open(old['view_path']) as im:canvas(im).save(view)
            jobs.append(('V3',history(item,'V3',view,old['status']),FORCED_PREFIX))
            for arm,h,prefix in jobs:
                batch=policy.batch(h,prefix);ids=batch['input_ids'][0].tolist()
                if len(ids)+256>8192:raise ValueError('context budget exceeded')
                records.append(dict(question_id=item['question_id'],cohort=item['cohort'],arm=arm,
                    input_tokens=len(ids),input_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                    image_grid_thw=batch['image_grid_thw'].tolist()))
    result=dict(status='passed',scope='real processor input preflight only; no generation or new grounding pixels',
        protocol_sha256=sha256(ART/'protocol.json'),script_sha256=sha256(__file__),
        model_weights_loaded=False,GPU_used=False,inference_executed=False,new_tool_pixels_checked=False,
        records=len(records),questions=len(items),unique_originals=len(images_seen),grounding_inputs=len(ground_seen),
        max_input_tokens=max(r['input_tokens'] for r in records),max_output_budget=256,context_limit=8192,
        CPU_seconds=time.monotonic()-started,inputs=records,evidence_verified=False)
    write_json(output,result)
    return {k:v for k,v in result.items() if k!='inputs'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True)
    print(json.dumps(check(parser.parse_args().output),ensure_ascii=False))
