#!/usr/bin/env python
"""Run bounded actual CPU owner repair, GPU answers and CPU scoring.

Usage: PYTHONPATH=src python scripts/run_owner_repair_probe.py. Frozen train
inputs only, one GPU child, at most30s GPU wait, no automatic inference retry.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.owner_repair_probe import ART,protocol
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
    protocol();out=ROOT/'artifacts/runs'/utc_id('owner_repair_probe_v1');out.mkdir()
    state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    try:
        for stage in ('locate','answer','report'):
            if stage=='answer':free()
            command=[sys.executable,'-m','mirrorframe.owner_repair_probe',stage,'--output',str(out if stage=='report' else out/stage)];tick=time.perf_counter()
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT);state.update(status=stage,child_pid=child.pid,command=command);write_json(out/'controller.json',state);code=child.wait()
            state['stages'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.perf_counter()-tick))
            if code:raise RuntimeError(stage+' failed')
        state.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as exc:state.update(status='failed',error=repr(exc));raise
    finally:write_json(out/'controller.json',state)
    print(json.dumps(state))


if __name__=='__main__':main()
