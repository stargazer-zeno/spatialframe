"""Run resumable API annotation for frozen full inventory, without training.

Usage: PYTHONPATH=src python scripts/annotation/pipeline_full.py prepare|new-run|
labels|animal-tools|human-candidates|human-tools|report|publish|controller
--data DATA --run RUN [--smoke]. Controller is intended for server tmux.
"""
import argparse
from pathlib import Path
import subprocess
import sys
from mirrorframe import pipeline_full as m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','new-run','labels','animal-tools','human-candidates','human-tools','report','publish','controller','status'])
    p.add_argument('--data',default=str(m.ROOT));p.add_argument('--run');p.add_argument('--env',default=m.ENV);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.action=='prepare':print(m.prepare(a.data,a.env));return
    if not a.run:p.error('--run required')
    if a.action=='new-run':print(m.start_run(a.data,a.run,a.env,a.smoke))
    elif a.action=='labels':m.execute(a.run,a.env)
    elif a.action=='animal-tools':m.execute(a.run,a.env,'animal_tools')
    elif a.action=='human-candidates':m.human_candidates(a.run,a.env)
    elif a.action=='human-tools':m.human_tools(a.run,a.env)
    elif a.action=='report':print(m.compile_results(a.run,a.env))
    elif a.action=='publish':m.publish(a.run,a.env)
    elif a.action=='status':
        for f in sorted(Path(a.run).glob('*status.json')):print(f.name,f.read_text())
    else:
        run=Path(a.run).resolve()
        with m.exclusive(run/'controller_owner'):
            try:
                for phase in ['labels','animal-tools','human-candidates','human-tools','report']:
                    m.atom(run/'controller_status.json',dict(status='running',phase=phase,utc=m.now()))
                    subprocess.run([sys.executable,__file__,phase,'--run',str(run),'--env',a.env],check=True)
                m.atom(run/'controller_status.json',dict(status='awaiting_actual_assistant_review',utc=m.now(),training_started=False))
            except BaseException as e:
                m.atom(run/'controller_status.json',dict(status='failed',error=type(e).__name__+': '+str(e),utc=m.now()));raise


if __name__=='__main__':main()
