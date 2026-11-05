#!/usr/bin/env python
"""Run frozen categorical-answer RL/SFT pilot, reload checks and held scoring.

Usage: PYTHONPATH=src python scripts/run_answer_bandit.py. One free GPU child,
at most30s GPU wait, stop on any failed engineering gate, no inference retries.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.answer_bandit import ART,protocol
from mirrorframe.pipeline_resources import ROOT
from mirrorframe.pipeline_v1 import available_gpu,utc_id
from mirrorframe.io import write_json


def free():
    for i in range(7):
        try:return available_gpu()
        except RuntimeError:
            if i==6:raise
            time.sleep(5)


def main():
    protocol();free();out=ROOT/'artifacts/runs'/utc_id('answer_bandit_v1');out.mkdir();state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    jobs=[('smoke',['train','--arm','RL','--smoke']),('reload_smoke',['reload','--checkpoint',str(out/'smoke/adapter')]),('train_RL',['train','--arm','RL']),('reload_RL',['reload','--checkpoint',str(out/'train_RL/adapter')]),('train_SFT',['train','--arm','SFT','--budget-from',str(out/'train_RL')]),('reload_SFT',['reload','--checkpoint',str(out/'train_SFT/adapter')]),('eval_Init',['evaluate','--arm','Init']),('eval_RL',['evaluate','--arm','RL','--checkpoint',str(out/'train_RL/adapter')]),('eval_SFT',['evaluate','--arm','SFT','--checkpoint',str(out/'train_SFT/adapter')]),('report',['report'])]
    try:
        for stage,args in jobs:
            if stage!='report':free()
            command=[sys.executable,'-m','mirrorframe.answer_bandit',*args,'--output',str(out if stage=='report' else out/stage)];tick=time.perf_counter()
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT);state.update(status=stage,child_pid=child.pid,command=command);write_json(out/'controller.json',state);code=child.wait()
            state['stages'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.perf_counter()-tick))
            if code:raise RuntimeError(stage+' failed')
        state.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as exc:state.update(status='failed',error=repr(exc));raise
    finally:write_json(out/'controller.json',state)
    print(json.dumps(state))


if __name__=='__main__':main()
