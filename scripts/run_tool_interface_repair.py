#!/usr/bin/env python
"""Run one repair smoke then one formal experiment inside server tmux.

Usage: PYTHONPATH=src python scripts/run_tool_interface_repair.py.
Reads frozen protocol; writes launch/controller/child logs and preserves partial
runs. Sequential single-GPU subprocesses, no retries or resource waiters.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mirrorframe.tool_interface_repair import ART, ROOT
from mirrorframe.pipeline_v1 import utc_id
from mirrorframe.io import write_json, sha256


def main():
    output=ROOT/'artifacts/runs'/utc_id('tool_interface_repair_v1')
    output.mkdir(exist_ok=False)
    state=dict(status='running',host=os.uname().nodename,pid=os.getpid(),command=sys.argv,
               run=str(output),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
               protocol_sha256=sha256(ART/'protocol.json'),completed=[])
    write_json(ART/'launch.json',state)
    try:
        for stage in ('smoke','formal'):
            command=[sys.executable,'-m','mirrorframe.tool_interface_repair','run','--output',str(output/stage)]
            if stage=='smoke':command.append('--smoke')
            with (output/(stage+'.log')).open('x') as log:
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                state.update(stage=stage,child_pid=child.pid,child_command=command)
                write_json(output/'controller.json',state);write_json(ART/'launch.json',state)
                tick=time.monotonic();code=child.wait()
            state['completed'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.monotonic()-tick))
            if code:raise RuntimeError(stage+' failed; no retry')
            terminal=json.loads((output/stage/'status.json').read_text())
            if terminal['status']!='complete':raise ValueError('child incomplete')
        state['status']='compute_complete_audit_pending'
    except Exception as exc:state.update(status='partial',error=repr(exc))
    state.pop('child_pid',None);state['ended_utc']=utc_id('end')
    write_json(output/'controller.json',state);write_json(ART/'launch.json',state)
    print(json.dumps(state),flush=True)
    return 0 if state['status']=='compute_complete_audit_pending' else 1

if __name__=='__main__':sys.exit(main())
