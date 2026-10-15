"""Independently verify and compact a complete train counterfactual teacher run.

Usage: conda run -n spatialframe python scripts/check_trajectory_teacher.py C0|ST.
Inputs frozen train requests and raw run; outputs immutable compact evidence and
verification JSON under trajectory_sft_v1. No inference or answer repair.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from mirrorframe.io import read_jsonl,sha256,write_json
from mirrorframe.input_variants import request,parse


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('group',choices=['C0','ST'])
    group=parser.parse_args().group;root=Path('artifacts/trajectory_sft_v1')
    index=json.loads((root/('teacher_'+group+'_execution.json')).read_text());run=Path(index['path'])
    if index['status']!='complete':raise ValueError('complete run required')
    rows=read_jsonl(run/'raw.jsonl');items={r['sample_id']:r for r in json.loads((root/'train_inputs.json').read_text())}
    if len(rows)!=640 or {r['sample_id'] for r in rows}!=set(items):raise ValueError('coverage mismatch')
    if sha256(run/'raw.jsonl')!=index['raw_sha256']:raise ValueError('raw changed')
    config=json.loads((run/'config.json').read_text())
    if config['protocol_sha256']!=sha256(root/'teacher_protocol.json'):raise ValueError('protocol changed')
    tools={}
    if group=='ST':
        tool_index=json.loads((root/'tools_execution.json').read_text());file=Path(tool_index['path'])/'tools.jsonl'
        if tool_index['status']!='complete' or sha256(file)!=config['tools_sha256']:raise ValueError('tool identity mismatch')
        tools={row['sample_id']:row for row in read_jsonl(file)}
    for row in rows:
        payload=request(items[row['sample_id']],group,tools.get(row['sample_id']))
        if row['group']!=group or parse(row['raw']['text'],group)!=(row['semantic_answer'],row['reason']):
            raise ValueError('parse mismatch')
        if row['prompt_sha256']!=hashlib.sha256(payload['prompt'].encode()).hexdigest():raise ValueError('prompt mismatch')
        if row['image_sha256']!=sha256(payload['image']):raise ValueError('image mismatch')
    for name,digest in config['provenance']['source_sha256'].items():
        if sha256(run/'source_snapshot'/name)!=digest:raise ValueError('source snapshot mismatch')
    out=root/('teacher_'+group);out.mkdir(exist_ok=False)
    for name in ('raw.jsonl','config.json','status.json','gpu.json'):shutil.copyfile(run/name,out/name)
    write_json(root/('teacher_'+group+'_verification.json'),dict(status='passed',records=len(rows),
        format_failures=sum(r['reason'] is not None for r in rows),raw_sha256=index['raw_sha256'],
        source_commit=config['source_commit'],source_snapshot_verified=True,prompt_and_image_identity_verified=True))
    print('verified',group,len(rows))


if __name__=='__main__':main()
