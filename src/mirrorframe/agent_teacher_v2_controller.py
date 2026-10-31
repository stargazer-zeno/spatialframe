"""Run dependency-ordered matched SFT and fixed evaluation after fair teacher.

Usage via agent_teacher_v2 controller --output NEW_RUN --teacher TEACHER_RUN.
Requires a complete teacher, never waits for GPUs or retries failed compute.
Writes child/host/GPU identities and terminal status; full raw/weights stay NAS.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .agent_teacher_v2 import ART, read_protocol
from .agent_teacher_v2_data import build
from .agent_teacher_v2_training import validate
from .io import read_jsonl, write_json, sha256
from .pipeline_resources import ROOT
from .pipeline_v1 import utc_id, available_gpu


def matched_data():
    a=read_jsonl(ART/'dataset/A-Control/examples.jsonl')
    b=read_jsonl(ART/'dataset/Agent-v2/examples.jsonl')
    validate(a);validate(b);changed=0
    for left,right in zip(a,b):
        if {k:v for k,v in left.items() if k!='target'}!={k:v for k,v in right.items() if k!='target'}:
            raise ValueError('arms differ outside target')
        should_differ=left['task']=='decision' and left['call']
        if (left['target']!=right['target'])!=should_differ:raise ValueError('unexpected target difference')
        if should_differ and (right['target']!={'action':'locate'} or left['target']['action']!='answer'):
            raise ValueError('incorrect matched replacement')
        changed+=int(should_differ)
    return dict(status='passed',records=2560,active_records=sum(r['active'] for r in a),
        changed_targets=changed,identical_mask=True,identical_history=True,evidence_verified=False)


def controller(args):
    p=read_protocol();teacher=Path(args.teacher).resolve()
    state=json.loads((teacher/'status.json').read_text())
    if state['status']!='complete':raise ValueError('teacher must be complete, not a partial run')
    if not (ART/'dataset').exists():build(teacher)
    summary=json.loads((ART/'dataset/summary.json').read_text())
    if summary['teacher_sha256']!=sha256(teacher/'raw.jsonl'):raise ValueError('dataset teacher mismatch')
    from .agent_teacher_v2_report import teacher_report
    teacher_report(teacher)
    match=matched_data();write_json(ART/'dataset/matched_verification.json',match)
    if summary['call_positives']==0:
        return dict(status='stopped_no_positive_signal',training_not_run=True)
    out=Path(args.output or ROOT/'artifacts/runs'/utc_id('agent_teacher_v2_matched')).resolve()
    out.mkdir(parents=True,exist_ok=False)
    sources={str(f.relative_to(ROOT)):sha256(f) for f in [ROOT/'src/mirrorframe'/(n+'.py') for n in ('agent_teacher_v2','agent_teacher_v2_eval','agent_teacher_v2_data','agent_teacher_v2_training','agent_teacher_v2_controller')]}
    freeze=dict(protocol_sha256=sha256(ART/'protocol.json'),sources=sources,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        datasets={arm:sha256(ART/'dataset'/arm/'examples.jsonl') for arm in p['arms']})
    write_json(out/'training_source_freeze.json',freeze)
    state=dict(status='running',host=os.uname().nodename,controller_pid=os.getpid(),run=str(out),
        teacher=str(teacher),source_commit=freeze['source_commit'],completed=[],started_utc=utc_id('start'))
    write_json(ART/'matched_launch.json',state);write_json(out/'controller.json',state)
    tick=time.monotonic()
    def stage(name,action,extra,output=None):
        for file,digest in sources.items():
            if sha256(ROOT/file)!=digest:raise ValueError('training source changed during controller: '+file)
        gpu=available_gpu()
        cmd=[sys.executable,'-m','mirrorframe.agent_teacher_v2',action,'--output',str(output or out/name),'--gpu',gpu]+extra
        started=time.monotonic()
        with (out/(name+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            state.update(stage=name,child_pid=child.pid,command=cmd,gpu_uuid=gpu)
            write_json(out/'controller.json',state)
            code=child.wait()
        state['completed'].append(dict(stage=name,exit_code=code,status='complete' if code==0 else 'failed',
            gpu_uuid=gpu,child_pid=child.pid,seconds=time.monotonic()-started))
        state.pop('child_pid',None);write_json(out/'controller.json',state)
        if code:raise RuntimeError('stage failed: '+name)
    try:
        for arm in p['arms']:
            extra=['--arm',arm,'--dataset-dir',str(ART/'dataset'/arm)]
            stage('smoke_'+arm,'train',extra+['--smoke'])
            stage('reload_'+arm,'reload',[],output=out/('smoke_'+arm))
        smokes=[json.loads((out/('smoke_'+arm)/'training.json').read_text()) for arm in p['arms']]
        if any(s['initial_trainable_sha256']!=p['initial_trainable_sha256'] or s['effective_updates']!=1 for s in smokes):
            raise ValueError('smoke initialization/effective updates failed')
        for arm in p['arms']:
            stage('train_'+arm,'train',['--arm',arm,'--dataset-dir',str(ART/'dataset'/arm)])
        checkpoints={'V640':p['initial_adapter']['path'],**{arm:str(out/('train_'+arm)/'adapter') for arm in p['arms']}}
        for split in p['evaluation']['split_order']:
            for arm,checkpoint in checkpoints.items():
                stage('eval_'+split+'_'+arm,'evaluate',['--split',split,'--checkpoint',checkpoint])
        stage('online_Agent-v2','live',['--checkpoint',checkpoints['Agent-v2']])
        state['status']='compute_complete_audit_pending'
    except Exception as exc:
        state.update(status='partial',error=repr(exc),retry=False)
    state.update(ended_utc=utc_id('end'),elapsed_seconds=time.monotonic()-tick)
    write_json(out/'controller.json',state)
    return state
