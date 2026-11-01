"""Observe one identified live bias run, then execute CPU validation/reporting.

Usage: PYTHONPATH=src python scripts/finish_tool_response_bias_analysis.py.
Reads formal_launch.json and the owner's real /proc identity; never launches
inference, waits for GPUs, retries, trains, commits or pushes. Writes stage logs
and terminal analysis status. The user-facing interpretation remains manual.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from mirrorframe.tool_response_bias_v1 import ART
from mirrorframe.io import write_json


def main():
    launch=json.loads((ART/'execution/formal_launch.json').read_text())
    if launch['host']!=socket.gethostname():raise ValueError('wrong owner host')
    run=Path(launch['run']);pid=launch['pid'];proc=Path('/proc')/str(pid)
    expected_command=b'mirrorframe.tool_response_bias_v1'
    if not proc.exists() or expected_command not in (proc/'cmdline').read_bytes():raise ValueError('live inference identity missing')
    start=(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
    status_path=ART/'execution/analysis_status.json'
    state=dict(host=socket.gethostname(),pid=os.getpid(),observed_pid=pid,observed_start_ticks=start,run=str(run),status='observing_live_inference',stages=[])
    write_json(status_path,state);deadline=time.monotonic()+1200
    try:
        while True:
            status=json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
            alive=proc.exists()
            if alive and (proc/'stat').read_text().rsplit(')',1)[1].split()[19]!=start:raise ValueError('PID reused')
            if status.get('status')=='failed':raise RuntimeError('inference failed; no retry')
            if not alive:
                if status.get('status')!='complete':raise RuntimeError('inference exited incomplete')
                break
            if time.monotonic()>deadline:raise TimeoutError('observation limit; inference untouched')
            time.sleep(5)
        state['status']='cpu_analysis';write_json(status_path,state)
        commands=[('input_audit',[sys.executable,'scripts/audit_tool_response_bias_inputs.py',str(run)]),
                  ('report',[sys.executable,'-m','mirrorframe.tool_response_bias_report',str(run)]),
                  ('independent_scores',[sys.executable,'scripts/audit_tool_response_bias_scores.py',str(run)]),
                  ('browser',[sys.executable,'scripts/check_tool_response_bias_page.py'])]
        for name,cmd in commands:
            with (ART/'execution'/(name+'_console.log')).open('w') as stream:
                result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
            state['stages'].append(dict(name=name,command=cmd,exit_code=result.returncode));write_json(status_path,state)
            if result.returncode:raise RuntimeError(name+' failed; see log')
        state['status']='cpu_analysis_complete'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc));raise
    finally:
        state['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());write_json(status_path,state)

if __name__=='__main__':main()
