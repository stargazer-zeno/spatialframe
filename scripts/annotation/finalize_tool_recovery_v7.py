"""Chain completion/audits after the existing live V7 batch without restarting it.

Usage: PYTHONPATH=src python scripts/annotation/finalize_tool_recovery_v7.py --base RUN.
Run in server tmux. Poll only the identified existing task, stop on failure or a
missing live handle, then perform one technical completion and prepare pending
final-review sheets. Never marks the overall data-correction goal complete.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from mirrorframe.io import write_json,sha256


def read_states(parent):
    """Retry a non-atomic writer's transient empty/partial JSON without restarting it."""
    for attempt in range(3):
        try:
            return [json.loads(p.read_text()) for p in parent.glob('*_status.json')]
        except json.JSONDecodeError:
            if attempt == 2:
                raise
            time.sleep(0.2)


def main(parent, operations='artifacts/tool_recovery_v7/operations'):
    parent=Path(parent).resolve();ops=Path(operations);ops.mkdir(exist_ok=False)
    sources=[Path('scripts/annotation')/name for name in ['finalize_tool_recovery_v7.py','repair_tool_recovery_technical_failures.py','audit_tool_recovery_completion.py','prepare_tool_recovery_final_check.py','summarize_tool_recovery_delivery.py','report_tool_recovery_v5.py']]
    bindings={str(p.resolve()):sha256(p) for p in sources}
    write_json(ops/'config.json',dict(base=str(parent),host=socket.gethostname(),bindings=bindings,created_utc=datetime.now(timezone.utc).isoformat()))
    for p in sources:(ops/p.name).write_bytes(p.read_bytes())
    def status(state,**extra):
        import os
        record=dict(status=state,host=socket.gethostname(),pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**extra)
        write_json(ops/'status.json',record)
        with (ops/'events.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(json.dumps(record,ensure_ascii=False),flush=True)
    def run(script,*args):
        for p,h in bindings.items():assert sha256(p)==h,p
        status('running_delivery_step',script=script)
        subprocess.run([sys.executable,'scripts/annotation/'+script,*map(str,args)],check=True)
    try:
        status('waiting_for_identified_live_base')
        while True:
            try:
                states=read_states(parent)
            except json.JSONDecodeError:
                live=subprocess.run(['tmux','has-session','-t','tool-recovery-v7-full'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
                if not live:
                    raise
                status('waiting_after_transient_status_read')
                time.sleep(30)
                continue
            if any(s.get('status')=='failed' for s in states):raise RuntimeError('base task recorded a failure; no automatic restart')
            live=subprocess.run(['tmux','has-session','-t','tool-recovery-v7-full'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
            published=parent/'publish_status.json'
            if published.exists() and json.loads(published.read_text())['status']=='complete' and not live:break
            if not live:raise RuntimeError('base handle ended before complete publication')
            time.sleep(30)
        run('report_tool_recovery_v5.py','--out',parent,'--artifacts','artifacts/tool_recovery_v7/full')
        run('summarize_tool_recovery_delivery.py','--run',parent,'--out','artifacts/tool_recovery_v7/full/delivery_metrics.json')
        completion=Path('artifacts/runs')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+socket.gethostname()+'_tool_recovery_v7_technical_completion')
        write_json(ops/'completion_run.json',dict(run=str(completion.resolve())))
        run('repair_tool_recovery_technical_failures.py','prepare','--base',parent,'--out',completion)
        run('repair_tool_recovery_technical_failures.py','run','--out',completion)
        run('repair_tool_recovery_technical_failures.py','publish','--out',completion)
        run('audit_tool_recovery_completion.py','--run',completion,'--out','artifacts/tool_recovery_v7/completed')
        run('prepare_tool_recovery_final_check.py','--run',parent,'--completion',completion,'--out','artifacts/tool_recovery_v7/final_check')
        status('automation_finished_final_visual_check_pending',completion=str(completion.resolve()),next='Codex must inspect fixed samples, expand any error groups, verify publication/page/tests, report and push; goal not complete yet')
    except BaseException as exc:
        status('failed',error=type(exc).__name__+': '+str(exc));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',required=True);p.add_argument('--operations',default='artifacts/tool_recovery_v7/operations');a=p.parse_args();main(a.base,a.operations)
