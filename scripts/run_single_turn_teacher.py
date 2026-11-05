#!/usr/bin/env python
"""Run frozen teacher smoke then formal exactly once; preserve failures.

Usage: PYTHONPATH=src python scripts/run_single_turn_teacher.py. Writes a unique
UTC/host run and launch/controller records; never waits for GPU or retries.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mirrorframe.pipeline_resources import ROOT
from mirrorframe.pipeline_v1 import available_gpu, utc_id
from mirrorframe.single_turn_teacher import ART, frozen
from mirrorframe.io import write_json


def main():
    frozen();available_gpu()
    out=ROOT/'artifacts/runs'/utc_id('single_turn_teacher_v1');out.mkdir()
    state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[])
    write_json(ART/'launch.json',state)
    try:
        for stage in ('smoke','formal'):
            available_gpu()
            cmd=[sys.executable,'-m','mirrorframe.single_turn_teacher','run','--output',str(out/stage)]
            if stage=='smoke':cmd+=['--smoke']
            tick=time.perf_counter()
            with (out/(stage+'.log')).open('x') as log:
                child=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                state.update(status=stage,child_pid=child.pid);write_json(out/'controller.json',state)
                code=child.wait()
            state['stages'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.perf_counter()-tick))
            if code:raise RuntimeError(stage+' failed')
        state.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:write_json(out/'controller.json',state)
    print(json.dumps(state))


if __name__=='__main__':main()
