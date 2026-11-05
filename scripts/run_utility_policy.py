#!/usr/bin/env python
"""Sequential sampled update/reload, then non-identical-policy evaluation.

Usage: PYTHONPATH=src python scripts/run_utility_policy.py. One GPU child at a
time, <=30s transition resource wait, no inference retry. Identical selected
policies skip reserved evaluation with an explicit terminal reason.
"""
import json
import os
import subprocess
import sys
import time
from mirrorframe.utility_policy import ART,protocol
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
    protocol();free();out=ROOT/'artifacts/runs'/utc_id('utility_policy_v1');out.mkdir()
    state=dict(host=os.uname().nodename,pid=os.getpid(),run=str(out),status='starting',stages=[]);write_json(ART/'launch.json',state)
    jobs=[('smoke','mirrorframe.utility_policy_run',['smoke','--output',str(out/'smoke')]),
          ('reload','mirrorframe.utility_policy_run',['reload','--smoke-run',str(out/'smoke'),'--output',str(out/'reload')]),
          ('evaluate','mirrorframe.utility_policy_run',['evaluate','--output',str(out/'evaluate')]),
          ('live','mirrorframe.utility_policy_run',['live','--output',str(out/'live')])]
    heads={a:json.loads((ART/'heads'/(a+'.json')).read_text()) for a in ('Init','Utility','Supervised')}
    fields=('mean','std','weight','bias')
    if all(all(heads[a][k]==heads['Init'][k] for k in fields) for a in ('Utility','Supervised')):
        jobs=jobs[:2]
        state['evaluation_status']='not_run_identical_selected_policies'
        state['evaluation_reason']='Both training arms selected step0; cannot strictly improve accuracy or calls over identical matched control. Preserve reserved sources.'
    else:state['evaluation_status']='scheduled'
    try:
        for stage,module,args in jobs:
            if stage!='reload':free()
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
