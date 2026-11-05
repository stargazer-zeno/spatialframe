#!/usr/bin/env python
"""Run selected hidden router only after its frozen source-CV gain check passes.

Usage: PYTHONPATH=src python scripts/run_hidden_router.py. Sequential GPU smoke,
CPU reload, real evaluation and online tools; at most one GPU, <=30s waits.
No new model calls or reserved outcomes if CV fails; explicit terminal record.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.hidden_router import ART,protocol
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
    protocol();training=json.loads((ART/'training.json').read_text());out=ROOT/'artifacts/runs'/utc_id('hidden_router_v1');out.mkdir()
    state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    jobs=[('smoke',['smoke','--output',str(out/'smoke')]),('reload',['reload','--smoke-run',str(out/'smoke'),'--output',str(out/'reload')]),
        ('evaluate',['evaluate','--output',str(out/'evaluate')]),('live',['live','--output',str(out/'live')])]
    if not training['cv_added_information']:
        jobs=[];state['evaluation_status']='not_run_no_cv_advantage'
    else:state['evaluation_status']='scheduled'
    try:
        for stage,args in jobs:
            if stage!='reload':free()
            command=[sys.executable,'-m','mirrorframe.hidden_router_run',*args];tick=time.perf_counter()
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                state.update(status=stage,child_pid=child.pid,command=command);write_json(out/'controller.json',state);code=child.wait()
            state['stages'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.perf_counter()-tick))
            if code:raise RuntimeError(stage+' failed')
        state.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as exc:state.update(status='failed',error=repr(exc));raise
    finally:write_json(out/'controller.json',state)
    print(json.dumps(state))


if __name__=='__main__':main()
