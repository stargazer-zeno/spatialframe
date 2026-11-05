#!/usr/bin/env python
"""Run one bounded box-only observation probe on frozen training sources.

Usage: PYTHONPATH=src python scripts/run_box_observation_probe.py. Sequential
smoke/collect GPU children and CPU report, <=30s GPU waits, no automatic retries.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.box_observation_probe import ART,protocol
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
    protocol();free();out=ROOT/'artifacts/runs'/utc_id('box_observation_probe_v1');out.mkdir()
    state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    try:
        for stage,args in [('smoke',['run','--output',str(out/'smoke'),'--smoke']),('collect',['run','--output',str(out/'collect')]),('report',['report','--output',str(out)])]:
            if stage!='report':free()
            command=[sys.executable,'-m','mirrorframe.box_observation_probe',*args];tick=time.perf_counter()
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT);state.update(status=stage,child_pid=child.pid,command=command);write_json(out/'controller.json',state);code=child.wait()
            state['stages'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.perf_counter()-tick))
            if code:raise RuntimeError(stage+' failed')
        state.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as exc:state.update(status='failed',error=repr(exc));raise
    finally:write_json(out/'controller.json',state)
    print(json.dumps(state))


if __name__=='__main__':main()
