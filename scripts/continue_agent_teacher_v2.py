#!/usr/bin/env python
"""Continue this exact live teacher into matched compute inside server tmux.

Usage: python scripts/continue_agent_teacher_v2.py --teacher-controller RUN.
Observes the verified live controller process (not a GPU waiter), then requires
its terminal success. Runs one matched controller and CPU report/recount; no
retries, no restart of teacher/training, no RL. Writes durable process states.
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
from mirrorframe.pipeline_v1 import utc_id
from mirrorframe.io import write_json, sha256


def process(pid):
    base=Path('/proc')/str(pid)
    try:
        fields=(base/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start_ticks=fields[19],ppid=int(fields[1]),
            argv=[v.decode() for v in (base/'cmdline').read_bytes().split(b'\0') if v])
    except FileNotFoundError:return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-controller',required=True)
    args=parser.parse_args();read_protocol()
    teacher_controller=Path(args.teacher_controller).resolve()
    previous=json.loads((teacher_controller/'controller.json').read_text())
    if previous['host']!=os.uname().nodename:raise ValueError('owning host required')
    if previous['run']!=str(teacher_controller):raise ValueError('run mismatch')
    parent=process(previous['controller_pid'])
    if previous['status']=='running':
        child=process(previous['child_pid'])
        if not parent or not child or child['argv']!=previous['command'] or child['ppid']!=parent['pid']:
            raise ValueError('live teacher process identity not proven')
    elif previous['status']!='complete':raise ValueError('teacher not live or successful')
    output=ROOT/'artifacts/runs'/utc_id('agent_teacher_v2_matched')
    logdir=ART/'continuation';logdir.mkdir(exist_ok=False)
    state=dict(status='waiting_verified_teacher',host=os.uname().nodename,pid=os.getpid(),
        teacher_controller=str(teacher_controller),observed_parent=parent,run=str(output),
        command=sys.argv,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    write_json(logdir/'status.json',state)
    frozen={str(f):sha256(f) for f in [ROOT/'src/mirrorframe'/(n+'.py') for n in ('agent_teacher_v2','agent_teacher_v2_eval','agent_teacher_v2_data','agent_teacher_v2_training','agent_teacher_v2_controller')]}
    try:
        while parent:
            now=process(parent['pid'])
            if not now or now['start_ticks']!=parent['start_ticks']:break
            time.sleep(10)
        terminal=json.loads((teacher_controller/'controller.json').read_text())
        if terminal['status']!='complete' or terminal['exit_code']!=0:raise ValueError('teacher terminated without success')
        for file,digest in frozen.items():
            if sha256(file)!=digest:raise ValueError('continuation source changed: '+file)
        def run_stage(name,command):
            with (logdir/(name+'.log')).open('x') as log:
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                state.update(status='running',stage=name,child_pid=child.pid,child_command=command)
                write_json(logdir/'status.json',state)
                result=child.wait()
            state.setdefault('completed',[]).append(dict(stage=name,exit_code=result,child_pid=child.pid))
            state.pop('child_pid',None);write_json(logdir/'status.json',state)
            if result:raise RuntimeError('stage failed: '+name)
        teacher=str(teacher_controller/'teacher')
        run_stage('matched',[sys.executable,'-m','mirrorframe.agent_teacher_v2','controller','--teacher',teacher,'--output',str(output)])
        if output.exists():
            terminal=json.loads((output/'controller.json').read_text())
            if terminal['status']!='compute_complete_audit_pending':raise ValueError('matched compute incomplete: '+terminal['status'])
            run_stage('report',[sys.executable,'-m','mirrorframe.agent_teacher_v2','report','--teacher',teacher,'--output',str(output)])
            run_stage('independent',[sys.executable,'scripts/audit_agent_teacher_v2.py','--run',str(output)])
        else:
            summary=json.loads((ART/'dataset/summary.json').read_text())
            if summary['call_positives']!=0:raise ValueError('missing matched run despite positives')
            run_stage('report',[sys.executable,'-m','mirrorframe.agent_teacher_v2','report','--teacher',teacher])
        state['status']='compute_report_complete_delivery_pending'
    except Exception as exc:state.update(status='partial',error=repr(exc),retry=False)
    state['ended_utc']=utc_id('end');write_json(logdir/'status.json',state)
    print(json.dumps(state,ensure_ascii=False),flush=True)
    return 0 if state['status']=='compute_report_complete_delivery_pending' else 1

if __name__=='__main__':sys.exit(main())
