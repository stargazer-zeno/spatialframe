"""Freeze fair V640 teacher, matched SFT and evaluation conditions.

Usage: python -m mirrorframe.agent_teacher_v2 prepare|teacher|evaluate|live.
Reads accepted historical resources without changing them; writes versioned
protocol, isolation evidence and exact inference runs. Never starts RL.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from .io import read_jsonl, write_json, sha256
from .pipeline_resources import ROOT, ART as PARENT_ART, read_protocol as parent_protocol, Replay
from .visual_sft_eval import checkpoint_identity

ART=ROOT/'artifacts/agent_teacher_v2'


def isolation(items):
    expected=dict(old_train=640,new_train=640,calibration=106,old_dev=200,new_eval=184)
    if Counter(r['split'] for r in items)!=expected:raise ValueError('split counts')
    if len({r['question_id'] for r in items})!=1770:raise ValueError('duplicate question')
    pairs=defaultdict(list)
    for row in items:
        if not row['accepted']:raise ValueError('unaccepted question')
        pairs[row['pair_id']].append(row)
    for rows in pairs.values():
        if len(rows)!=2 or {r['frame'] for r in rows}!={'body','screen'}:raise ValueError('incomplete pair')
        for key in ('source_group','image_sha256','split'):
            if len({r[key] for r in rows})!=1:raise ValueError('pair identity mismatch')
    counts={}
    for key in ('source_group','pair_id','image_sha256'):
        seen=defaultdict(set)
        for r in items:seen[r[key]].add(r['split'])
        if any(len(v)>1 for v in seen.values()):raise ValueError('split leakage: '+key)
        counts[key]=len(seen)
    return dict(status='passed',counts=expected,identities=counts,evidence_verified=False)


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('protocol already frozen')
    parent=parent_protocol()
    old=json.loads(Path(parent['parent_protocol']).read_text())
    items=read_jsonl(PARENT_ART/'inputs.jsonl');audit=isolation(items)
    mapping=ROOT/'artifacts/visual_agent_sft_v1/model_index.json'
    initial=json.loads(mapping.read_text())['initial']
    if initial!=parent['v640'] or checkpoint_identity(initial['path'])!=initial:
        raise ValueError('V640 index/weight mismatch')
    if initial!=old['initial_adapter']:raise ValueError('V640 parent identity mismatch')
    if json.loads((Path(old['model'])/'.spatialframe-download.json').read_text())!=old['model_download']:
        raise ValueError('base manifest changed')
    images={}
    tools=Counter();provider=Replay(parent)
    for item in items:
        if item['image'] not in images:
            images[item['image']]=sha256(item['image'])
        if images[item['image']]!=item['image_sha256']:raise ValueError('image changed')
        tools[provider(item['image'],item['question'])['status']]+=1
    p=dict(parent)
    p.pop('rl');p.pop('sft')
    for key in ('model_download','initial_trainable_sha256','micro_batch','gradient_accumulation',
                'warmup_steps','weight_decay','betas','eps','amsgrad','clip_norm','attention'):
        p[key]=old[key]
    p.update(version='agent_teacher_v2',initial_adapter=initial,learning_rate=5e-5,epochs=1,
        optimizer_steps=320,lora_rank=8,lora_alpha=16,lora_dropout=0,
        parent_protocol_sha256=sha256(PARENT_ART/'protocol.json'),
        teacher_modes=['C0_FORCED_ANSWER','FIXED'],teacher_answer_reuse=False,
        generation=dict(do_sample=False,max_new_tokens=256,max_decision_tokens=32,max_pixels=262144),
        arms=['A-Control','Agent-v2'],record_order='seeded question order; adjacent decision then tool_answer slots',
        slot1='Agent-v2 locate iff legal D wrong, legal T correct, tool ok; A-Control answer on same positives; both answer iff D legal correct and T not correct; else zero loss',
        slot2='both accepted answer after identical actual tool history including unavailable',
        mask_rule='identical effective masks; inactive slots retained in accumulation, zero loss without model CE',
        weights='1 for every active record; 0 inactive; divide each micro loss by8',
        smoke='first call, direct, inactive decision, unavailable tool_answer, then first four tool_answer records; both arms; disposable; same 320-step LR schedule',
        training=dict(dtype='bfloat16',freeze_vision=True,gradient_checkpointing=True,
            scheduler='step/8 for steps1..8 then (320-step)/312; final step LR0',
            optimizer='AdamW',final_only=True,formal_reload_V640=True),
        gate='zero strict call positives => stop training/evaluation; opportunity audit and report only',
        evaluation=dict(models=['V640','A-Control','Agent-v2'],modes=['C0_FORCED_ANSWER','FIXED','DYNAMIC'],
            split_order=['calibration','old_dev','new_eval'],question_counts=[106,200,184],
            bootstrap_replicates=2000,bootstrap_seed=20260920,bootstrap_unit='source_group',
            primary_metric='both questions correct / all pairs',all_failures_in_denominator=True,
            old_dev_subgroups='original80 and added20 from frozen source metadata',
            primary_comparisons=['Agent-v2 DYNAMIC minus A-Control DYNAMIC','Agent-v2 DYNAMIC minus Agent-v2 C0_FORCED_ANSWER','Agent-v2 DYNAMIC minus Agent-v2 FIXED'],
            auxiliary=['A-Control and V640 C0_FORCED_ANSWER','historical Agent reference'],
            no_calibration_tuning=True,no_post_eval_retraining=True),
        online=dict(ids=parent['live_ids'],mode='DYNAMIC',model='Agent-v2',actual_backend_only=True),
        inference_reuse='no old answers reused; existing exact-identity real observations only',
        conclusion='recommend RL only if dynamic improves vs matched control and own direct in both evaluation splits; CI crossing zero is candidate only; otherwise at most one tool improvement; never execute RL',
        historical_exposure=True,evidence_verified=False)
    files=[mapping,PARENT_ART/'protocol.json',ROOT/'docs/agent_teacher_v2_protocol.md',ART/'user_request.txt']
    p['v2_identities']={str(f):sha256(f) for f in files}
    p['v2_core_sources']={str(f.relative_to(ROOT)):sha256(f) for f in [ROOT/'src/mirrorframe'/(n+'.py') for n in
        ('pipeline_v1','pipeline_resources','visual_agent_dialogue','trajectory_dialogue','model','visual_training','agent_teacher_v2_eval')]}
    write_json(ART/'resource_check.json',dict(audit,host=os.uname().nodename,images=len(images),
        tools=dict(tools),adapter=initial,import_root=str(ROOT/'src'),parent_handoff='5dc4cabf4d9bb21983e2790c686479620772752a'))
    write_json(ART/'protocol.json',p)
    return dict(status='frozen',sha256=sha256(ART/'protocol.json'),isolation=audit)


def read_protocol():
    parent_protocol()
    p=json.loads((ART/'protocol.json').read_text())
    for path,digest in p['v2_identities'].items():
        if sha256(path)!=digest:raise ValueError('v2 frozen resource changed: '+path)
    for path,digest in p['v2_core_sources'].items():
        if sha256(ROOT/path)!=digest:raise ValueError('v2 frozen core changed: '+path)
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','teacher','evaluate','live','build','train','reload','controller','report','teacher-audit'])
    parser.add_argument('--output');parser.add_argument('--gpu');parser.add_argument('--checkpoint')
    parser.add_argument('--split',choices=['calibration','old_dev','new_eval'])
    parser.add_argument('--teacher')
    parser.add_argument('--dataset-dir');parser.add_argument('--arm',choices=['A-Control','Agent-v2'])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':result=prepare()
    elif args.action in ('report','teacher-audit'):
        from .agent_teacher_v2_report import report, teacher_report
        result=teacher_report(Path(args.teacher)) if args.action=='teacher-audit' else report(args)
    elif args.action=='controller':
        from .agent_teacher_v2_controller import controller
        result=controller(args)
    elif args.action=='build':
        from .agent_teacher_v2_data import build
        result=build(args.output)
    elif args.action=='train':
        from .agent_teacher_v2_training import train
        result=train(args)
    elif args.action=='reload':
        from .agent_teacher_v2_training import reload_check
        result=reload_check(args)
    else:
        from .agent_teacher_v2_eval import infer
        result=infer(args)
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
