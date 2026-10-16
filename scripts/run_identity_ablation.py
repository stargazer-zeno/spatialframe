#!/usr/bin/env python
"""Run the frozen identity ablation sequentially on its assigned GPU.

Usage: PYTHONPATH=src python scripts/run_identity_ablation.py. Reads a completed
I smoke and frozen protocol; writes per-stage logs/status and launches independent
fresh train/evaluate subprocesses. A failed group does not skip independent groups.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path('artifacts/identity_ablation_v1')
smoke=json.loads((root/'smoke_I.json').read_text())
if smoke['status']!='smoke_complete':raise RuntimeError('successful smoke required')
results=[]
for action,group in [('train',g) for g in ('A','G','I')]+[('evaluate',g) for g in ('BASE','A','G','I')]:
    cmd=[sys.executable,'-m','mirrorframe.identity_ablation',action,'--group',group]
    item=dict(action=action,group=group,argv=cmd,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    with (root/f'{action}_{group}.log').open('x') as stream:
        result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
    item.update(returncode=result.returncode,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    results.append(item)
    (root/'sequence.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(item),flush=True)
if any(r['returncode'] for r in results):sys.exit(1)
