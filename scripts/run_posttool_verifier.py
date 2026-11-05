#!/usr/bin/env python
"""Run bounded train-only observed-state collection and source-CV fitting.

Usage: PYTHONPATH=src python scripts/run_posttool_verifier.py. One GPU child at
a time, <=30s resource waits, no inference retries; no reserved evaluation.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.posttool_verifier import ART,protocol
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
    protocol();free();out=ROOT/'artifacts/runs'/utc_id('posttool_verifier_v1');out.mkdir()
    state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    jobs=[('smoke','mirrorframe.posttool_collect',['--smoke','--output',str(out/'smoke')]),
        ('collect','mirrorframe.posttool_collect',['--output',str(out/'collect')]),
        ('fit','mirrorframe.posttool_verifier',['fit','--run',str(out/'collect')])]
    try:
        for stage,module,args in jobs:
            if stage!='fit':free()
            tick=time.perf_counter();command=[sys.executable,'-m',module,*args]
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
