#!/usr/bin/env python
"""Sequential smoke/reload, two independent trainings, calibration and live runs.

Usage: PYTHONPATH=src python scripts/run_single_turn_agent.py. One child GPU at
most; free-GPU checks wait <=30s at transitions, never retry failed inference.
Writes UTC/host run/controller identity and preserves every partial stage.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.single_turn_agent import ART, protocol
from mirrorframe.pipeline_resources import ROOT
from mirrorframe.pipeline_v1 import available_gpu, utc_id
from mirrorframe.io import write_json


def free():
    for attempt in range(7):
        try:return available_gpu()
        except RuntimeError:
            if attempt==6:raise
            time.sleep(5)


def main():
    protocol();free();out=ROOT/'artifacts/runs'/utc_id('single_turn_agent_v1');out.mkdir()
    state=dict(run=str(out),host=os.uname().nodename,pid=os.getpid(),stages=[],status='starting')
    write_json(ART/'launch.json',state)
    jobs=[('smoke',['train','--arm','Agent','--smoke']),('reload',['reload','--checkpoint',str(out/'smoke/adapter')])]
    jobs += [('train_'+arm,['train','--arm',arm]) for arm in ('Control','Agent')]
    jobs += [('eval_'+arm,['evaluate']+([] if arm=='V640' else ['--checkpoint',str(out/('train_'+arm)/'adapter')])) for arm in ('V640','Control','Agent')]
    jobs += [('live',['live','--checkpoint',str(out/'train_Agent/adapter')])]
    try:
        for stage,args in jobs:
            free();cmd=[sys.executable,'-m','mirrorframe.single_turn_agent',*args,'--output',str(out/stage)]
            tick=time.perf_counter()
            with (out/(stage+'.log')).open('x') as stream:
                child=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                state.update(status=stage,child_pid=child.pid,command=cmd);write_json(out/'controller.json',state)
                code=child.wait()
            state['stages'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.perf_counter()-tick))
            if code:raise RuntimeError(stage+' failed')
        state.update(status='complete',finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    except BaseException as exc:state.update(status='failed',error=repr(exc));raise
    finally:write_json(out/'controller.json',state)
    print(json.dumps(state))


if __name__=='__main__':main()
