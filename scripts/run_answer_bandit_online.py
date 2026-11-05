#!/usr/bin/env python
"""Run one bounded full online agent reproduction and CPU report.

Usage: PYTHONPATH=src python scripts/run_answer_bandit_online.py. One free GPU,
<=30s resource wait, actual CPU tools inside the episode, no automatic retries.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.answer_bandit_online import ART,protocol
from mirrorframe.pipeline_resources import ROOT
from mirrorframe.pipeline_v1 import available_gpu,utc_id
from mirrorframe.io import write_json


def main():
    protocol()
    for i in range(7):
        try:available_gpu();break
        except RuntimeError:
            if i==6:raise
            time.sleep(5)
    out=ROOT/'artifacts/runs'/utc_id('answer_bandit_online_v1');out.mkdir();state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    try:
        for stage,action in [('online','run'),('report','report')]:
            command=[sys.executable,'-m','mirrorframe.answer_bandit_online',action,'--output',str(out/'online')];tick=time.perf_counter()
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT);state.update(status=stage,child_pid=child.pid,command=command);write_json(out/'controller.json',state);code=child.wait()
            state['stages'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.perf_counter()-tick))
            if code:raise RuntimeError(stage+' failed')
        state.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as exc:state.update(status='failed',error=repr(exc));raise
    finally:write_json(out/'controller.json',state)
    print(json.dumps(state))


if __name__=='__main__':main()
