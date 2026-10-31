#!/usr/bin/env python
"""Independently validate tokenized input and untouched generated text on CPU.

Usage: python scripts/check_agent_teacher_v2_tokens.py --run MATCHED_RUN
  --teacher TEACHER_RUN. Reads all complete raw and actual image histories;
reconstructs each unique processor input, decodes every saved completion, and
writes hashes/counts. No model weights, inference, gold repair or GPU used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mirrorframe.agent_teacher_v2 import ART, read_protocol
from mirrorframe.io import read_jsonl, sha256, write_json
from mirrorframe.pipeline_v1 import Policy


def check(run,teacher):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(4)
    p=read_protocol();processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=p['max_pixels'];processor.image_processor.size['longest_edge']=p['max_pixels']
    policy=Policy(None,processor);seen={};manifest={};turns=0;tick=time.monotonic()
    paths=[Path(teacher)]+[path for path in Path(run).iterdir() if path.is_dir() and path.name.startswith(('eval_','online_'))]
    if len(paths)!=11:raise ValueError('expected teacher, nine evaluations, online')
    for path in paths:
        status=json.loads((path/'status.json').read_text());digest=sha256(path/'raw.jsonl')
        if status['status']!='complete' or digest!=status['raw_sha256']:raise ValueError('incomplete/modified raw')
        count=0
        for record in read_jsonl(path/'raw.jsonl'):
            for turn in record['turns']:
                raw=turn['raw'];history=turn['history'];prefix=raw['forced_prefix']
                text=processor.tokenizer.decode(raw['completion_ids'],skip_special_tokens=True)
                if text!=raw['generated_text'] or raw['text']!=prefix+text:raise ValueError('output modified after generation')
                serialized=json.dumps(dict(history=history,prefix=prefix),sort_keys=True,ensure_ascii=False)
                key=hashlib.sha256(serialized.encode()).hexdigest()
                if key not in seen:
                    batch=policy.batch(history,prefix)
                    seen[key]=dict(input_ids=batch['input_ids'][0].tolist(),
                        visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2),
                        image_count=int(batch['image_grid_thw'].shape[0]))
                actual=seen[key]
                if actual['input_ids']!=raw['input_ids']:raise ValueError('input token mismatch')
                if actual['visual_tokens']!=raw['visual_tokens_per_pass'] or actual['image_count']!=raw['images_per_pass']:
                    raise ValueError('actual visual token/image count mismatch')
                if len(raw['completion_ids'])!=raw['generated_tokens']:raise ValueError('generated token count')
                count+=1;turns+=1
        manifest[path.name]=dict(path=str(path),raw_sha256=digest,turns=count)
        print(path.name,count,flush=True)
    result=dict(status='passed',raw_runs=len(paths),turns=turns,unique_input_histories=len(seen),sources=manifest,
        CPU_seconds=time.monotonic()-tick,output_text_unmodified=True,input_ids_reconstructed=True,
        actual_images_materialized=True,model_inference=False,evidence_verified=False)
    write_json(ART/'results/token_input_verification.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);parser.add_argument('--teacher',required=True)
    args=parser.parse_args();print(json.dumps(check(args.run,args.teacher),ensure_ascii=False))
