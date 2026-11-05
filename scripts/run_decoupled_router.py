#!/usr/bin/env python
"""Sequential router smoke, counterfactual collection, head fit and real routes.

Usage: PYTHONPATH=src python scripts/run_decoupled_router.py. One GPU child at a
time, <=30s transition resource wait, no inference retry. Preserves all failures.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.decoupled_router import ART,protocol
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
    protocol();free();out=ROOT/'artifacts/runs'/utc_id('decoupled_router_v1');out.mkdir()
    state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    jobs=[('smoke','mirrorframe.decoupled_router',['collect','--smoke','--output',str(out/'smoke')]),
          ('collect','mirrorframe.decoupled_router',['collect','--output',str(out/'collect')]),
          ('fit','mirrorframe.router_head',['--run',str(out/'collect')]),
          ('evaluate','mirrorframe.decoupled_router',['evaluate','--output',str(out/'evaluate')]),
          ('live','mirrorframe.decoupled_router',['live','--output',str(out/'live')])]
    try:
        for stage,module,args in jobs:
            if stage!='fit':free()
            command=[sys.executable,'-m',module,*args];tick=time.perf_counter()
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
