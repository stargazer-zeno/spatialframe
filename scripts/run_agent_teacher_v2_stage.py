#!/usr/bin/env python
"""Run one immutable agent_teacher_v2 compute stage inside server-side tmux.

Usage: python scripts/run_agent_teacher_v2_stage.py teacher [--output PATH].
Reads frozen resources and checks one free GPU immediately before launch; writes
controller/child command, host, GPU UUID and terminal state. No retries/waiters.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mirrorframe.agent_teacher_v2 import ART, read_protocol
from mirrorframe.pipeline_resources import ROOT
from mirrorframe.pipeline_v1 import available_gpu, utc_id
from mirrorframe.io import write_json, sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['teacher'])
    parser.add_argument('--output')
    args=parser.parse_args();read_protocol()
    out=Path(args.output or ROOT/'artifacts/runs'/utc_id('agent_teacher_v2_teacher'))
    out.mkdir(parents=True,exist_ok=False)
    state=dict(status='starting',host=os.uname().nodename,controller_pid=os.getpid(),run=str(out),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protocol_sha256=sha256(ART/'protocol.json'),started_utc=utc_id('start'),resume_supported=False)
    write_json(ART/'teacher_launch.json',state);write_json(out/'controller.json',state)
    start=time.monotonic()
    try:
        gpu=available_gpu()
        cmd=[sys.executable,'-m','mirrorframe.agent_teacher_v2',args.action,'--output',str(out/'teacher'),'--gpu',gpu]
        with (out/'console.log').open('x') as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            state.update(status='running',child_pid=proc.pid,command=cmd,gpu_uuid=gpu)
            write_json(out/'controller.json',state)
            code=proc.wait()
        state.update(status='complete' if code==0 else 'failed',exit_code=code)
    except Exception as exc:state.update(status='failed',error=repr(exc))
    state.update(ended_utc=utc_id('end'),elapsed_seconds=time.monotonic()-start)
    write_json(out/'controller.json',state)
    print(json.dumps(state),flush=True)
    return 0 if state['status']=='complete' else 1

if __name__=='__main__':sys.exit(main())
