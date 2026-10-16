#!/usr/bin/env python
"""Run two independent smoke/train/evaluation sequences with persistent exit status.

Usage: PYTHONPATH=src python scripts/run_identity_match.py. Reads a frozen matching
protocol; writes per-stage logs/sequence records. Completed status indexes are skipped; the report independently audits their
artifacts. Interrupted stages are preserved and require recovery inspection.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path('artifacts/identity_match_v1')
results=json.loads((root/'sequence.json').read_text()) if (root/'sequence.json').exists() else []
for action,group,smoke in [('train',g,True) for g in ('M_ID','M_REP')]+[('train',g,False) for g in ('M_ID','M_REP')]+[('evaluate',g,False) for g in ('M_ID','M_REP')]:
    tag=('smoke' if smoke else action)+'_'+group
    index=root/f'{"smoke" if smoke else "training" if action=="train" else "evaluation"}_{group}.json'
    if index.exists():
        saved=json.loads(index.read_text())
        if saved['status'] in ('smoke_complete','training_complete','complete'):
            print('preserved completed '+tag,flush=True);continue
        print('preserved incomplete '+tag+': '+saved['status'],flush=True);continue
    if not smoke:
        required=root/f'{"smoke" if action=="train" else "training"}_{group}.json'
        if not required.exists() or json.loads(required.read_text())['status'] not in ('smoke_complete','training_complete'):
            print('dependency unavailable '+tag,flush=True);continue
    cmd=[sys.executable,'-m','mirrorframe.identity_match',action,'--group',group]+(['--smoke'] if smoke else [])
    item=dict(action=action,group=group,smoke=smoke,argv=cmd,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    with (root/f'{tag}.log').open('x') as stream:
        process=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
        item['pid']=process.pid
        (root/'active_stage.json').write_text(json.dumps(item,indent=2)+'\n')
        result=process.wait()
    item.update(returncode=result,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    results.append(item);(root/'sequence.json').write_text(json.dumps(results,indent=2)+'\n')
    (root/'active_stage.json').write_text(json.dumps(dict(status='stage_exited',**item),indent=2)+'\n')
    print(json.dumps(item),flush=True)
complete=all((root/f'evaluation_{g}.json').exists() and json.loads((root/f'evaluation_{g}.json').read_text())['status']=='complete' for g in ('M_ID','M_REP'))
(root/'sequence_exit_code.txt').write_text('0\n' if complete else '1\n')
sys.exit(0 if complete else 1)
