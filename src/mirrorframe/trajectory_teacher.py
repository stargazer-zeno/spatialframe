"""Frozen train-only C0/ST counterfactual inference for action supervision.

Usage: python -m mirrorframe.trajectory_teacher prepare|C0|ST.
Reads answer-free main-train inputs and the prior SFT adapter; ST additionally
requires the complete real tool run. Writes immutable raw predictions, never
gold-derived repairs. Each group is a complete independent run, not a resume.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from .io import read_jsonl,write_json,sha256
from .trajectory_tools import ROOT,verify as verify_tools
from .input_variants import request,parse
from .expansion_diagnostic import run_id
from .overlay_diagnostic import free_gpus
from .provenance import snapshot


def prepare():
    target=ROOT/'teacher_protocol.json'
    if target.exists():raise FileExistsError(target)
    verify_tools()
    from .input_search import verify
    parent=verify()
    write_json(target,dict(name='trajectory_sft_v1_counterfactual_teacher',
        created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        runner_sha256=sha256(__file__),parent_protocol_sha256=sha256('artifacts/input_search_v1/protocol.json'),
        input_sha256=sha256(ROOT/'train_inputs.json'),tool_protocol_sha256=sha256(ROOT/'tool_protocol.json'),
        model=parent['model'],adapter=str(Path(parent['training_run'])/'adapter'),
        adapter_sha256=parent['adapter_sha256'],seed=parent['seed'],max_pixels=262144,max_new_tokens=256,
        groups=['C0','ST'],questions=640,resume_supported=False,evidence_verified=False,
        action_rule='Main train only: locate iff actual tool status ok AND ST strictly correct AND C0 incorrect; otherwise answer accepted train target. No dev/reserve action labels.',
        supervision='640 decision turns plus640 observed-tool final state/answer turns. Earlier forced call in final-turn history is masked; natural failures retained. Machine-assisted counterfactual labels, not human action evidence.'))


def infer(group):
    verify_tools()
    p=json.loads((ROOT/'teacher_protocol.json').read_text())
    if sha256(__file__)!=p['runner_sha256']:raise ValueError('teacher runner changed')
    for path,key in ((ROOT/'train_inputs.json','input_sha256'),(ROOT/'tool_protocol.json','tool_protocol_sha256'),
                     (Path('artifacts/input_search_v1/protocol.json'),'parent_protocol_sha256')):
        if sha256(path)!=p[key]:raise ValueError('teacher input changed')
    items=json.loads((ROOT/'train_inputs.json').read_text())
    tools={};tool_digest=None
    if group=='ST':
        execution=json.loads((ROOT/'tools_execution.json').read_text())
        if execution['status']!='complete':raise ValueError('complete tool run required')
        file=Path(execution['path'])/'tools.jsonl';tool_digest=sha256(file)
        if tool_digest!=execution['tools_sha256']:raise ValueError('tool raw changed')
        rows=read_jsonl(file);tools={r['sample_id']:r for r in rows}
        if len(rows)!=640 or set(tools)!={r['sample_id'] for r in items}:raise ValueError('tool coverage mismatch')
        for item in items:
            row=tools[item['sample_id']]
            if row['image_sha256']!=item['image_sha256'] or sha256(row['view_path'])!=row['view_sha256']:
                raise ValueError('tool image changed')
    index=ROOT/('teacher_'+group+'_execution.json')
    if index.exists():raise FileExistsError('preserve prior teacher run')
    output=Path('artifacts/runs')/run_id('trajectory_teacher_'+group);output.mkdir(parents=True)
    identity=dict(path=str(output),pid=os.getpid(),group=group)
    write_json(index,dict(identity,status='starting'))
    try:
        began=time.monotonic()
        while True:
            available,raw=free_gpus()
            if available:break
            if time.monotonic()-began>=60:raise RuntimeError('No free GPU within60s; waiter exits')
            time.sleep(min(10,max(0,60-(time.monotonic()-began))))
        gpu,uuid=available[0];os.environ['CUDA_VISIBLE_DEVICES']=uuid
        write_json(output/'gpu.json',dict(index=gpu,uuid=uuid,before_load=raw))
        write_json(output/'config.json',dict(identity,protocol_sha256=sha256(ROOT/'teacher_protocol.json'),
            tools_sha256=tool_digest,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            provenance=snapshot(output,p['model'])))
        import torch
        from .model import HFPolicy
        torch.manual_seed(p['seed']);torch.set_num_threads(4)
        policy=HFPolicy(p['model'],max_pixels=p['max_pixels'],max_new_tokens=p['max_new_tokens'],adapter=p['adapter'])
        with (output/'raw.jsonl').open('x') as stream:
            for number,item in enumerate(items,1):
                payload=request(item,group,tools.get(item['sample_id']))
                torch.cuda.reset_peak_memory_stats()
                raw=policy.generate([payload['image']],payload['prompt'])
                answer,reason=parse(raw['text'],group)
                row=dict(sample_id=item['sample_id'],group=group,raw=raw,semantic_answer=answer,reason=reason,
                    image_sha256=sha256(payload['image']),prompt_sha256=hashlib.sha256(payload['prompt'].encode()).hexdigest())
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                write_json(output/'status.json',dict(status='running',group=group,records=number))
                if number%20==0:print(group,number,flush=True)
        result=dict(identity,status='complete',records=number,raw_sha256=sha256(output/'raw.jsonl'))
        write_json(output/'status.json',result);write_json(index,result)
    except Exception as exc:
        result=dict(identity,status='failed',error=repr(exc))
        write_json(output/'status.json',result);write_json(index,result)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','C0','ST'])
    args=parser.parse_args()
    prepare() if args.action=='prepare' else infer(args.action)
