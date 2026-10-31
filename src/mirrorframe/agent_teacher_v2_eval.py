"""Fair teacher and matched-model inference for agent_teacher_v2.

Called by agent_teacher_v2 teacher/evaluate/live; reads frozen public inputs,
uses unchanged pipeline Policy/rollout and writes exact outputs to new NAS runs.
"""
import json
import os
import subprocess
import time
from pathlib import Path
from .pipeline_v1 import (MODES,utc_id,available_gpu,load_policy,rollout,OnlineTool)
from .pipeline_resources import ROOT,ART,Replay
from .io import read_jsonl,write_json,sha256
from .visual_sft_eval import checkpoint_identity
from .visual_training import claim_gpu
from .agent_teacher_v2 import ART as PILOT, read_protocol as read_pilot


def infer(args):
    p=read_pilot();checkpoint=args.checkpoint or p['initial_adapter']['path']
    all_items=read_jsonl(ART/'inputs.jsonl')
    byid={r['question_id']:r for r in all_items}
    if args.action=='teacher':
        items=[byid[k] for k in p['train_order']]
        modes=['C0_FORCED_ANSWER','FIXED']
    elif args.action=='live':
        items=[byid[k] for k in p['live_ids']];modes=['DYNAMIC']
    else:
        items=[r for r in all_items if r['split']==args.split]
        modes=list(MODES)
    if not items:raise ValueError('empty inference selection')
    out=Path(args.output or ROOT/'artifacts/runs'/utc_id('agent_teacher_v2_'+args.action)).resolve()
    out.mkdir(parents=True,exist_ok=False)
    config=dict(action=args.action,adapter=checkpoint_identity(checkpoint),protocol_sha256=sha256(PILOT/'protocol.json'),
        command=list(__import__('sys').argv),host=os.uname().nodename,pid=os.getpid(),modes=modes,
        expected_records=len(items)*len(modes),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        tool_mode='cache_replay' if args.action in ('teacher','evaluate') else 'actual_on_demand',resume_supported=False)
    write_json(out/'config.json',config);count=0
    try:
        write_json(out/'gpu.json',claim_gpu(args.gpu or available_gpu()))
        from .provenance import snapshot
        config['provenance']=snapshot(out,p['model'])
        tick=time.perf_counter();policy=load_policy(p,checkpoint)
        config['model_load_seconds']=time.perf_counter()-tick
        config['generation_config']=policy.model.generation_config.to_dict()
        from .pipeline_training import named_hash
        config['loaded_lora_sha256']=named_hash({n:v for n,v in policy.model.named_parameters() if 'lora_' in n})
        training_record=Path(checkpoint).parent/'training.json'
        if training_record.exists() and config['loaded_lora_sha256']!=json.loads(training_record.read_text())['final_trainable_sha256']:
            raise ValueError('loaded checkpoint tensors differ from saved training result')
        if checkpoint==p['initial_adapter']['path'] and config['loaded_lora_sha256']!=p['initial_trainable_sha256']:
            raise ValueError('V640 tensor identity mismatch')
        write_json(out/'config.json',config)
        provider=Replay(p) if config['tool_mode']=='cache_replay' else OnlineTool(p,out)
        with (out/'raw.jsonl').open('x') as stream:
            for i,item in enumerate(items):
                ordered=list(reversed(modes)) if args.action=='live' and i%2 else modes
                for mode in ordered:
                    record=rollout(policy,item['image'],item['question'],mode,provider)
                    if sha256(item['image'])!=item['image_sha256']:raise ValueError('image changed during inference')
                    record.update({k:item[k] for k in ('question_id','question_version','image_sha256') if k in item})
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(out/'status.json',dict(status='running',completed=count,total=config['expected_records']))
                    print(args.action,count,config['expected_records'],mode,flush=True)
        write_json(out/'status.json',dict(status='complete',completed=count,raw_sha256=sha256(out/'raw.jsonl')))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=count,error=repr(exc),partial_preserved=True));raise
    return str(out)

