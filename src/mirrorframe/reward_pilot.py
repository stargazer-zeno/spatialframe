"""Accuracy-first reward pilot orchestration and immutable resource selection.

Usage: python -m mirrorframe.reward_pilot prepare|diagnose|controller|train|
evaluate|report --output RUN. Inputs: accepted Agent, frozen train/calibration,
real replay and historical raw. Outputs: isolated pilot evidence; no dev tuning.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from .io import read_jsonl,write_json,sha256
from .pipeline_resources import ROOT,ART,read_protocol
from .pipeline_v1 import available_gpu,utc_id

PILOT=ROOT/'artifacts/reward_pilot_v1'
FORMAL=ROOT/'artifacts/runs/20261024T085010Z_pengxingchen-91_pipeline_formal'


def select(items):
    groups=defaultdict(list)
    for row in items:
        if row['split'] in ('old_train','new_train'):groups[row['source_group']].append(row)
    rng=random.Random(20260920);chosen=[]
    for part in ('upper','lower'):
        pool=sorted(k for k,v in groups.items() if {r['part'] for r in v}=={part})
        for key in rng.sample(pool,16):
            rows=groups[key]
            if len(rows)!=2 or {r['frame'] for r in rows}!={'body','screen'}:raise ValueError('invalid pair')
            chosen.extend(sorted(rows,key=lambda r:r['frame']))
    rng.shuffle(chosen)
    cal=[r for r in items if r['split']=='calibration']
    if len(cal)!=106 or len({r['source_group'] for r in cal})!=53:raise ValueError('calibration denominator')
    for key in ('source_group','image_sha256','pair_id'):
        if {r[key] for r in chosen}&{r[key] for r in cal}:raise ValueError('train/calibration overlap '+key)
    return chosen,cal


def prepare():
    p=read_protocol();items=read_jsonl(ART/'inputs.jsonl');train,cal=select(items)
    PILOT.mkdir(exist_ok=True)
    if (PILOT/'protocol.json').exists():raise FileExistsError('pilot protocol exists')
    p.update(version='accuracy_reward_pilot_v1',parent_protocol_sha256=sha256(ART/'protocol.json'),
        train_order=[r['question_id'] for r in train],calibration_ids=[r['question_id'] for r in cal],
        selection=dict(seed=20260920,upper_sources=16,lower_sources=16,source_groups=32,questions=64),
        pilot=dict(arms={'cost':.02,'acc':0.},steps=16,warmup=2,smoke_steps=2,
            training_wall_budget=28800,evaluation_wall_budget=3600,accuracy_first=True,
            stop_after_report=True,no_new_dev_inference=True))
    p['rl']=dict(p['rl'],question_visits=64,max_rollouts=256,max_updates=16,warmup_steps=2,
        reward='correct - arm_penalty * tool_requests; arm_penalty cost=.02, acc=0')
    p['pilot_sources']={str(f.relative_to(ROOT)):sha256(f) for f in (ROOT/'src/mirrorframe').glob('reward_pilot*.py')}
    p['frozen_training_sha256']=sha256(ROOT/'src/mirrorframe/pipeline_training.py')
    write_json(PILOT/'protocol.json',p)
    write_json(PILOT/'selection.json',dict(train=train,calibration=cal,evidence_verified=False))
    return p['selection']


def read_pilot():
    parent=read_protocol();p=json.loads((PILOT/'protocol.json').read_text())
    if p['parent_protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('parent changed')
    if p['initial_adapter']!=parent['initial_adapter']:raise ValueError('wrong initial adapter')
    if sha256(ROOT/'src/mirrorframe/pipeline_training.py')!=p['frozen_training_sha256']:raise ValueError('frozen trainer changed')
    for file,digest in p['pilot_sources'].items():
        if sha256(ROOT/file)!=digest:raise ValueError('pilot source changed after freeze: '+file)
    train,cal=select(read_jsonl(ART/'inputs.jsonl'))
    if p['train_order']!=[r['question_id'] for r in train] or p['calibration_ids']!=[r['question_id'] for r in cal]:raise ValueError('selection changed')
    return p


def controller(output):
    p=read_pilot();out=Path(output or ROOT/'artifacts/runs'/utc_id('reward_pilot')).resolve()
    out.mkdir(exist_ok=False,parents=True)
    state=dict(status='running',host=os.uname().nodename,pid=os.getpid(),run=str(out),completed=[])
    write_json(PILOT/'launch.json',dict(state,protocol_sha256=sha256(PILOT/'protocol.json')))
    write_json(out/'status.json',state)
    start=time.monotonic();train_deadline=start+28800
    def stage(name,action,deadline,extra):
        remaining=deadline-time.monotonic()
        if remaining<=0:
            state['completed'].append(dict(stage=name,status='not_run_budget'));return False
        cmd=[sys.executable,'-m','mirrorframe.reward_pilot',action,'--output',str(out/name)]+extra
        try:gpu=available_gpu()
        except RuntimeError as exc:
            state['completed'].append(dict(stage=name,status='not_run_resource',error=str(exc)));return False
        cmd+=['--gpu',gpu];tick=time.monotonic()
        with (out/(name+'.log')).open('x') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state.update(stage=name,child_pid=proc.pid,command=cmd)
            write_json(out/'status.json',state)
            try:code=proc.wait(timeout=max(.01,deadline-time.monotonic()));status='complete' if code==0 else 'failed'
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                code=proc.returncode;status='budget_interrupted'
        state['completed'].append(dict(stage=name,status=status,exit_code=code,wall_seconds=time.monotonic()-tick,gpu=gpu))
        state.pop('child_pid',None);write_json(out/'status.json',state)
        return status=='complete'
    smoke_ok=stage('smoke','train',train_deadline,['--arm','acc','--smoke'])
    if smoke_ok:
        t=json.loads((out/'smoke/training.json').read_text())
        smoke_ok=t['effective_update'] and t['sampling_alignment_max_abs']<=1e-5 and t['initial_reference_logprob_max_abs']<=1e-6
    finished=[]
    if smoke_ok:
        for arm in ('cost','acc'):
            if stage('train_'+arm,'train',train_deadline,['--arm',arm]):finished.append(arm)
    eval_deadline=time.monotonic()+3600
    for arm in finished:
        stage('eval_'+arm,'evaluate',eval_deadline,['--checkpoint',str(out/('train_'+arm)/'adapter')])
    state.update(status='compute_complete' if len(finished)==2 and all(x['status']=='complete' for x in state['completed']) else 'partial',
        elapsed_seconds=time.monotonic()-start)
    state.pop('stage',None);state.pop('command',None);write_json(out/'status.json',state)
    from .reward_pilot_report import report
    try:report(out)
    except Exception as exc:
        write_json(out/'report_failure.json',dict(error=repr(exc)));raise
    return state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','diagnose','controller','train','evaluate','report'])
    parser.add_argument('--output');parser.add_argument('--gpu');parser.add_argument('--checkpoint')
    parser.add_argument('--arm',choices=['cost','acc'],default='acc');parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();args.modes=None
    if args.action=='prepare':result=prepare()
    elif args.action=='diagnose':
        from .reward_pilot_report import diagnose
        result=diagnose()
    elif args.action=='controller':result=controller(args.output)
    elif args.action=='train':
        from .reward_pilot_training import train
        result=train(args)
    elif args.action=='evaluate':
        from .reward_pilot_eval import infer
        result=infer(args)
    else:
        from .reward_pilot_report import report
        result=report(Path(args.output))
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
