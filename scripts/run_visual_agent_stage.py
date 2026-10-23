#!/usr/bin/env python
"""Persistent single-GPU v1 controller; run under tmux with --output and --gpu.

Reads frozen protocol. Runs dependency-ordered smoke/teacher/SFT/evaluation/report
and final unittest, saving child identities, logs and terminal status on the NAS.
No scientific-stage retry, partial inference resume, or GPU waiter is started.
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


def run(output,gpu):
    p=protocol();out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),TOKENIZERS_PARALLELISM='false')
    launch=dict(host=os.uname().nodename,pid=os.getpid(),output=str(out),gpu=gpu,
        command=sys.argv,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        controller_sha256=sha256(__file__),protocol_sha256=sha256(ART/'protocol.json'),resume_supported=False,
        tmux_session=os.environ.get('SPATIALFRAME_TMUX_SESSION'))
    write_json(ART/'launch.json',launch);write_json(out/'identity.json',launch)
    (out/'controller_snapshot.py').write_bytes(Path(__file__).read_bytes())
    base=[sys.executable,'-m','mirrorframe.visual_agent_run'];stages=[]
    def inference(name,action,adapter=None):
        cmd=base+[action,'--output',str(out/name),'--gpu',gpu]
        if adapter:cmd+=['--adapter',str(adapter)]
        stages.append((name,cmd))
    inference('smoke','smoke')
    inference('teacher','teacher')
    stages.append(('dataset',base+['dataset','--teacher',str(out/'teacher'),'--output',str(out/'dataset')]))
    stages.append(('training_smoke',base+['train','--dataset-dir',str(out/'dataset'),'--output',str(out/'training_smoke'),'--gpu',gpu,'--smoke']))
    inference('smoke_reload','live',out/'training_smoke/adapter')
    stages.append(('training',base+['train','--dataset-dir',str(out/'dataset'),'--output',str(out/'training'),'--gpu',gpu]))
    inference('evaluation_V640','evaluate')
    inference('evaluation_Agent','evaluate',out/'training/adapter')
    inference('live_Agent','live',out/'training/adapter')
    stages.append(('report',base+['report','--output',str(out)]))
    stages.append(('tests',[sys.executable,'-m','unittest','discover','-s','tests','-v']))
    history=[]
    for name,cmd in stages:
        tick=time.monotonic()
        with (out/(name+'.log')).open('x') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            current=dict(stage=name,pid=child.pid,command=cmd,log=str(out/(name+'.log')))
            write_json(out/'status.json',dict(status='running',controller_pid=os.getpid(),current=current,completed=history))
            code=child.wait()
        history.append(dict(current,exit_code=code,wall_seconds=time.monotonic()-tick))
        write_json(out/'status.json',dict(status='failed' if code else 'running',completed=history))
        if code:return code
    write_json(out/'status.json',dict(status='compute_complete_acceptance_pending',completed=history))
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',required=True);parser.add_argument('--gpu',required=True)
    args=parser.parse_args();sys.exit(run(args.output,args.gpu))
