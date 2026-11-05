#!/usr/bin/env python
"""Run serialization-compatible relational v2 smoke and formal sequentially.

Usage: PYTHONPATH=src python scripts/run_relational_tool_probe_v2.py inside tmux.
Consumes the protocol, writes launch/child logs and terminal controller state.
No retries, inference resume, training, GPU waiting or automatic RL.
"""
import json
import os
import subprocess
import sys
import time

from mirrorframe.relational_tool_probe_v2 import ART, ROOT
from mirrorframe.pipeline_v1 import utc_id, available_gpu
from mirrorframe.io import write_json, sha256


def main():
    available_gpu()  # Fail before creating a run if all GPUs are occupied.
    output=ROOT/'artifacts/runs'/utc_id('relational_tool_probe_v2')
    output.mkdir(exist_ok=False)
    state=dict(status='running',host=os.uname().nodename,pid=os.getpid(),command=sys.argv,
        run=str(output),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        protocol_sha256=sha256(ART/'protocol.json'),completed=[])
    write_json(ART/'launch.json',state)
    try:
        for stage in ('smoke','formal'):
            command=[sys.executable,'-m','mirrorframe.relational_tool_probe_v2','run','--output',str(output/stage)]
            if stage=='smoke':command.append('--smoke')
            with (output/(stage+'.log')).open('x') as log:
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                state.update(stage=stage,child_pid=child.pid,child_command=command)
                write_json(output/'controller.json',state);write_json(ART/'launch.json',state)
                tick=time.monotonic();code=child.wait()
            state['completed'].append(dict(stage=stage,pid=child.pid,exit_code=code,seconds=time.monotonic()-tick))
            if code:raise RuntimeError(stage+' failed; preserve partial and do not retry')
            terminal=json.loads((output/stage/'status.json').read_text())
            if terminal['status']!='complete':raise ValueError('incomplete stage')
            if stage=='smoke' and terminal['grounding_available']==0:
                raise ValueError('smoke produced no usable automatic geometry; formal not launched')
        state['status']='compute_complete_audit_pending'
    except Exception as exc:state.update(status='partial',error=repr(exc))
    state.pop('child_pid',None);state['ended_utc']=utc_id('end')
    write_json(output/'controller.json',state);write_json(ART/'launch.json',state)
    print(json.dumps(state),flush=True)
    return 0 if state['status']=='compute_complete_audit_pending' else 1


if __name__=='__main__':sys.exit(main())
