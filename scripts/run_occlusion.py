#!/usr/bin/env python
"""Persist smoke then evaluation exit records in a disconnect-safe tmux session.

Usage: PYTHONPATH=src python scripts/run_occlusion.py. Frozen preparation in,
stage PID/log/exit records out; preserves failed runs and does not auto-resume.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path('artifacts/occlusion_v1');sequence=[]
if (root/'sequence.json').exists():raise FileExistsError('inspect previous execution before recovery')
for action in ('smoke','evaluate'):
    cmd=[sys.executable,'-m','mirrorframe.occlusion',action]
    with (root/f'{action}.log').open('x') as stream:
        p=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
        record=dict(action=action,pid=p.pid,argv=cmd,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        (root/'active_stage.json').write_text(json.dumps(record)+'\n')
        code=p.wait()
    record.update(returncode=code,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    sequence.append(record);(root/'sequence.json').write_text(json.dumps(sequence,indent=2)+'\n')
    if code:break
(root/'sequence_exit_code.txt').write_text(str(code)+'\n')
sys.exit(code)
