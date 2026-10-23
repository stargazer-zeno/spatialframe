#!/usr/bin/env python
"""Continue completed Agent dependencies into a new complete evaluation run.

Usage: --parent COMPLETED_TRAINING_RUN --output NEW_RUN --gpu UUID. Preserves the
original failed zero-answer launch and maps only complete immutable dependency
stages. Does not resume inference or retrain. GPU readiness waits at most60s;
scientific children are never retried. Run under tmux for SSH independence.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mirrorframe.io import write_json,sha256
from mirrorframe.visual_agent_data import ART,protocol
from mirrorframe.visual_training import claim_gpu

DEPENDENCIES=['smoke','teacher','dataset','training_smoke','smoke_reload','training']


def complete_dependencies(parent):
    parent=Path(parent).resolve();state=json.loads((parent/'status.json').read_text())
    records=state['completed'][:6]
    if [r['stage'] for r in records]!=DEPENDENCIES or any(r['exit_code']!=0 for r in records):
        raise ValueError('all six dependency stages must already be complete')
    identity=json.loads((parent/'identity.json').read_text())
    if identity['host']!=os.uname().nodename:raise ValueError('owning-host verification required')
    if identity['protocol_sha256']!=sha256(ART/'protocol.json'):raise ValueError('parent protocol identity differs')
    if json.loads((parent/'training/config.json').read_text())['protocol']!=protocol():raise ValueError('training configuration differs')
    for r in records:
        path=Path('/proc')/str(r['pid'])/'cmdline'
        if path.exists() and str(parent).encode() in path.read_bytes():raise ValueError('dependency still running')
        name=r['stage']
        if name!='dataset':
            terminal=json.loads((parent/name/'status.json').read_text())
            if terminal['status'] not in ('complete','training_complete','smoke_complete'):raise ValueError('incomplete dependency')
            if 'raw_sha256' in terminal and sha256(parent/name/'raw.jsonl')!=terminal['raw_sha256']:raise ValueError('dependency raw changed')
    failed=state['completed'][6:]
    if len(failed)!=1 or failed[0]['stage']!='evaluation_V640' or failed[0]['exit_code']==0:raise ValueError('expected preserved failed initial evaluation')
    failure=json.loads((parent/'evaluation_V640/status.json').read_text())
    if failure['status']!='failed' or failure['completed']!=0 or (parent/'evaluation_V640/raw.jsonl').exists():raise ValueError('only zero-answer startup failure supported')
    from mirrorframe.visual_agent_training import verify
    before=sha256(parent/'training/verification.json');verify(parent/'training')
    if sha256(parent/'training/verification.json')!=before:raise ValueError('training verification changed')
    return [dict(r,reused_completed_stage=True,source_directory=str(parent/r['stage'])) for r in records],dict(directory=str(parent/'evaluation_V640'),record=failed[0],status=failure)


def readiness(gpu,limit=60):
    start=time.monotonic();attempts=[]
    while True:
        try:
            result=claim_gpu(gpu)
            return dict(status='available',wait_seconds=time.monotonic()-start,attempts=attempts,check=result)
        except RuntimeError as exc:
            attempts.append(dict(seconds=time.monotonic()-start,error=str(exc)))
            remaining=limit-(time.monotonic()-start)
            if remaining<=0:raise RuntimeError('GPU not available within60s; no waiter left') from exc
            time.sleep(min(2,remaining))


def run(parent,output,gpu):
    p=protocol();parent=Path(parent).resolve();history,failure=complete_dependencies(parent)
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    write_json(out/'dependency_paths.json',dict(version='completed_stage_path_map_v1',directories={name:str(parent/name) for name in DEPENDENCIES},parent_status_sha256=sha256(parent/'status.json'),note='Read-only references to complete stages; no inference resume or copied weights'))
    prior=ART/'launch.json';archived=ART/'launch_initial.json'
    if archived.exists():raise FileExistsError('continuation already registered')
    archived.write_bytes(prior.read_bytes())
    launch=dict(host=os.uname().nodename,pid=os.getpid(),output=str(out),gpu=gpu,command=sys.argv,
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),controller_sha256=sha256(__file__),
        protocol_sha256=sha256(ART/'protocol.json'),tmux_session=os.environ.get('SPATIALFRAME_TMUX_SESSION'),
        completed_dependencies_from=str(parent),initial_launch_sha256=sha256(archived),
        dependency_paths_sha256=sha256(out/'dependency_paths.json'),
        preserved_setup_failure=str(ROOT/'artifacts/runs/20261023T152444Z_pengxingchen-91_visual_agent_eval_v1'),
        preserved_zero_answer_failure=failure,resume_supported=False,
        continuation='Reuse complete dependencies only; all evaluation cells start fresh; no inference resume, no retraining')
    write_json(ART/'launch.json',launch);write_json(out/'identity.json',launch)
    (out/'controller_snapshot.py').write_bytes(Path(__file__).read_bytes())
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),TOKENIZERS_PARALLELISM='false')
    base=[sys.executable,'-m','mirrorframe.visual_agent_run'];stages=[]
    for name,action,adapter in [('evaluation_V640','evaluate',None),('evaluation_Agent','evaluate',parent/'training/adapter'),('live_Agent','live',parent/'training/adapter')]:
        cmd=base+[action,'--output',str(out/name),'--gpu',gpu]
        if adapter:cmd+=['--adapter',str(adapter)]
        stages.append((name,cmd,True))
    stages.extend([('report',base+['report','--output',str(out)],False),('tests',[sys.executable,'-m','unittest','discover','-s','tests','-v'],False)])
    for name,cmd,needs_gpu in stages:
        try:
            if needs_gpu:write_json(out/(name+'_readiness.json'),readiness(gpu))
        except BaseException as exc:
            write_json(out/'status.json',dict(status='failed_before_child',stage=name,error=repr(exc),completed=history,preserved_failure=failure));raise
        tick=time.monotonic()
        with (out/(name+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            current=dict(stage=name,pid=child.pid,command=cmd,log=str(out/(name+'.log')))
            write_json(out/'status.json',dict(status='running',controller_pid=os.getpid(),current=current,completed=history,preserved_failure=failure))
            code=child.wait()
        history.append(dict(current,exit_code=code,wall_seconds=time.monotonic()-tick))
        if code:
            write_json(out/'status.json',dict(status='failed',completed=history,preserved_failure=failure));return code
    write_json(out/'status.json',dict(status='compute_complete_acceptance_pending',completed=history,preserved_failure=failure))
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent','output','gpu'):parser.add_argument('--'+name,required=True)
    a=parser.parse_args();sys.exit(run(a.parent,a.output,a.gpu))
