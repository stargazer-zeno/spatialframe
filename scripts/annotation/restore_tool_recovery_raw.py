"""Restore NUL-corrupted V7 JSONL only when reconstruction matches its original SHA.

Usage: PYTHONPATH=src python scripts/annotation/restore_tool_recovery_raw.py --run RUN
--out EVIDENCE. Uses immutable candidates/selection plus intact view metadata;
archives damaged bytes and failed report before exact historical-hash restoration.
Does not call APIs, rerender images, change labels, or replace expected hashes.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
from PIL import Image
from mirrorframe.api_pose_recovery import selected_tool
from mirrorframe.io import sha256, read_jsonl, write_json


def restore(run, out):
    run=Path(run).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    path=run/'generated.jsonl';damaged=path.read_bytes();lines=damaged.splitlines(keepends=True)
    packet=read_jsonl(run/'packet.jsonl');indexes={}
    for phase,name in [('candidates','candidates.jsonl'),('select','selections.jsonl')]:
        state=json.loads((run/(phase+'_status.json')).read_text())
        assert state['status']=='complete' and state['sha256']==sha256(run/name)
        indexes[phase]={r['question_id']:r for r in read_jsonl(run/name)}
    assert len(lines)==len(packet)==774
    changes=[]
    for i,line in enumerate(lines):
        if b'\0' not in line:continue
        row=packet[i];q=row['question_id'];choice=indexes['select'][q]['result']
        selected=choice.get('value',{}).get('candidate_id') if choice['status']=='ok' else None
        assert sha256(row['image'])==row['image_sha256']
        with Image.open(row['image']) as im:tool=selected_tool(indexes['candidates'][q]['record'],selected,im.size)
        view=json.loads(line.split(b', "view": ',1)[1].decode().rstrip()[:-1])
        assert sha256(view['image'])==view['image_sha256']
        replacement=(json.dumps(dict(question_id=q,tool=tool,view=view),ensure_ascii=False)+'\n').encode()
        assert len(line)==len(replacement) and all(a==b for a,b in zip(line,replacement) if a!=0)
        changes.append(dict(line=i+1,question_id=q,nul_bytes=line.count(b'\0')));lines[i]=replacement
    assert changes
    restored=b''.join(lines);expected=json.loads((run/'render_status.json').read_text())['sha256']
    assert hashlib.sha256(restored).hexdigest()==expected,'Never accept a changed historical hash'
    with gzip.open(out/'damaged_generated.jsonl.gz','xb') as f:f.write(damaged)
    (out/'failed_report_status.json').write_bytes((run/'report_status.json').read_bytes())
    tmp=path.with_suffix('.restored.tmp')
    with tmp.open('xb') as f:f.write(restored);f.flush();os.fsync(f.fileno())
    assert sha256(tmp)==expected
    os.replace(tmp,path);assert sha256(path)==expected
    write_json(out/'restoration.json',dict(status='restored_exact_historical_sha256',run=str(run),damaged_sha256=hashlib.sha256(damaged).hexdigest(),restored_sha256=expected,changes=changes,cause='unknown; actual NUL corruption preserved',no_api_calls=True,no_changed_expected_hash=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args();restore(a.run,a.out)
