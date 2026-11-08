"""Complete frozen CPU V3 observations using current image paths, without gold inputs.

Usage: PYTHONPATH=src python scripts/annotation/complete_pipeline_1k_tools.py
 prepare|run|publish --out NEW_RUN [--smoke]
Prepare binds current inputs and validated old observations. Run writes only its
own raw/PNG files; no resume. Publish requires a complete formal run and preserves
obsolete records. Labels, reviewed geometry and training are never read here.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import socket
import time
from PIL import Image
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256
from mirrorframe.pipeline_resources import read_protocol

ROOT=Path('data/annotations/pipeline_1k_v1')
IDENTITY=('question_version','image_sha256','question')
PUBLIC=('question_id','question_version','image_sha256','image','question')


def partition(rows,old):
    """Reject conflicting IDs; preserve obsolete rows separately from valid reuse."""
    byid={r['question_id']:r for r in old}
    if len(byid)!=len(old) or len({r['question_id'] for r in rows})!=len(rows):raise ValueError('duplicate question ID')
    missing=[];reuse=[]
    for r in rows:
        if r['question_id'] not in byid:missing.append({k:r[k] for k in PUBLIC});continue
        if any(r[k]!=byid[r['question_id']].get(k) for k in IDENTITY):raise ValueError('changed input needs explicit observation migration')
        reuse.append(r['question_id'])
    return missing,reuse


def check_view(record):
    ob=record['observation'];v=ob.get('view',{})
    path=v.get('image') or ob.get('view_path');expected=v.get('image_sha256') or ob.get('view_sha256')
    if path and sha256(path)!=expected:raise ValueError('observation image changed')
    if ob['status']=='ok' and not path:raise ValueError('successful tool lacks real view')


def prepare(out,smoke):
    protocol=read_protocol();backend=protocol['backend']
    mapping_path=Path('artifacts/visual_assistance_prep_v1/resource_map.json')
    if sha256(mapping_path)!=backend['resource_mapping_sha256']:raise ValueError('resource mapping changed')
    mapping=json.loads(mapping_path.read_text());old=read_jsonl(ROOT/'observations.jsonl');rows=read_jsonl(ROOT/'inputs.jsonl')
    evidence=json.loads((ROOT/'tool_verification.json').read_text())
    if evidence['records_sha256']!=sha256(ROOT/'observations.jsonl') or evidence['backend']!=backend:raise ValueError('old tool identity unproven')
    prior=Path(evidence['run']);prior_config=json.loads((prior/'config.json').read_text())
    if prior_config['backend']!=backend or sha256(prior/'observations.jsonl')!=evidence['records_sha256']:raise ValueError('old raw/config mismatch')
    missing,reuse=partition(rows,old)
    for r in old:check_view(r)
    checked=set()
    for r in rows:
        path=Path(r['image']).resolve()
        if path not in checked:
            if sha256(path)!=r['image_sha256']:raise ValueError('input pixels changed')
            with Image.open(path) as im:im.verify()
            checked.add(path)
    models={}
    for p in list(Path(mapping['grounding']).glob('*'))+[Path(mapping['pose']['path'])]:
        if p.is_file():models[str(p)]=dict(sha256=sha256(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
    if models[mapping['pose']['path']]['sha256']!=backend['pose']['sha256']:raise ValueError('pose weights changed')
    selected=missing
    if smoke:
        # Exercise both historical image root and newly acquired paths without labels.
        selected=[]
        for external in (False,True):
            r=next((r for r in missing if ('pipeline_1k_sources_' in r['image'])==external),None)
            if r:selected.append(r)
    out.mkdir(parents=True,exist_ok=False)
    write_jsonl(out/'pending_inputs.jsonl',selected)
    (out/'previous_observations.jsonl').write_bytes((ROOT/'observations.jsonl').read_bytes())
    (out/'previous_tool_verification.json').write_bytes((ROOT/'tool_verification.json').read_bytes())
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    write_json(out/'config.json',dict(version='pipeline_1k_v3_completion_v1',smoke=smoke,inputs_sha256=sha256(ROOT/'inputs.jsonl'),previous_sha256=sha256(ROOT/'observations.jsonl'),pending_sha256=sha256(out/'pending_inputs.jsonl'),backend=backend,model_files=models,source_sha256=sha256(__file__),reuse_ids=reuse,expected_new=len(selected),expected_total=len(rows),obsolete_ids=sorted(set(r['question_id'] for r in old)-set(r['question_id'] for r in rows)),host=socket.gethostname(),utc=datetime.now(timezone.utc).isoformat(),device='cpu',resume_supported=False,evidence_verified=False))
    write_json(out/'status.json',dict(status='prepared',pending=len(selected),reused=len(reuse)))
    print(json.dumps(dict(out=str(out),pending=len(selected),reuse=len(reuse),smoke=smoke)))


def bound(out):
    c=json.loads((out/'config.json').read_text())
    for p,expected in [(ROOT/'inputs.jsonl',c['inputs_sha256']),(ROOT/'observations.jsonl',c['previous_sha256']),(out/'pending_inputs.jsonl',c['pending_sha256']),(Path(__file__),c['source_sha256'])]:
        if sha256(p)!=expected:raise ValueError('bound file changed: '+str(p))
    if read_protocol()['backend']!=c['backend']:raise ValueError('backend changed')
    return c


def run(out):
    c=bound(out)
    if json.loads((out/'status.json').read_text())['status']!='prepared':raise ValueError('no resume/restart into existing run')
    for p,identity in c['model_files'].items():
        stat=Path(p).stat()
        if stat.st_size!=identity['size'] or stat.st_mtime_ns!=identity['mtime_ns']:raise ValueError('model changed since preflight')
    write_json(out/'status.json',dict(status='running',pid=os.getpid(),host=socket.gethostname(),records=0))
    start=time.monotonic();records=[]
    try:
        from mirrorframe.visual_assistance import DenseLocator,render
        locator=DenseLocator(c['backend']['grounding'],c['backend']['pose']['path'])
        with (out/'new_observations.jsonl').open('x') as stream:
            for r in read_jsonl(out/'pending_inputs.jsonl'):
                path=Path(r['image']).resolve()
                if sha256(path)!=r['image_sha256']:raise ValueError('pixels changed before execution')
                tick=time.perf_counter()
                with Image.open(path) as image:
                    image=image.convert('RGB');raw=locator(image,r['question'])
                    view=render(image,raw,'V3',out/'views'/(r['question_id']+'.png'))
                value=dict(execution_mode='actual',tool=raw,view=view,current_backend_seconds=time.perf_counter()-tick,cache_hits=0,failure_kind=raw.get('failure_kind'),status=raw['status'])
                rec={k:r[k] for k in ('question_id',)+IDENTITY};rec.update(observation=value,evidence_verified=False)
                stream.write(json.dumps(rec,ensure_ascii=False)+'\n');stream.flush();records.append(rec)
                write_json(out/'status.json',dict(status='running',pid=os.getpid(),host=socket.gethostname(),records=len(records),total=c['expected_new'],seconds=time.monotonic()-start))
                print('V3',len(records),c['expected_new'],raw['status'],flush=True)
        write_json(out/'status.json',dict(status='complete',records=len(records),seconds=time.monotonic()-start,raw_sha256=sha256(out/'new_observations.jsonl'),statuses=dict(Counter(r['observation']['status'] for r in records)),pid=os.getpid(),host=socket.gethostname()))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',records=len(records),error=repr(exc),pid=os.getpid(),host=socket.gethostname()));raise


def publish(out):
    c=bound(out);status=json.loads((out/'status.json').read_text())
    if c['smoke'] or status['status']!='complete':raise ValueError('only complete formal run can publish')
    new=read_jsonl(out/'new_observations.jsonl');pending=read_jsonl(out/'pending_inputs.jsonl')
    if len(new)!=c['expected_new'] or sha256(out/'new_observations.jsonl')!=status['raw_sha256']:raise ValueError('incomplete raw')
    for r,p in zip(new,pending):
        if any(r[k]!=p[k] for k in ('question_id',)+IDENTITY):raise ValueError('raw input identity mismatch')
        if r['observation']['tool']['is_gold'] is not False:raise ValueError('gold tool output')
        check_view(r)
    old=read_jsonl(out/'previous_observations.jsonl');combined=old+new
    current=read_jsonl(ROOT/'inputs.jsonl');missing,reused=partition(current,combined)
    if missing or len(reused)!=c['expected_total']:raise ValueError('current denominator incomplete')
    write_jsonl(out/'observations.jsonl',combined)
    write_jsonl(ROOT/'observations.jsonl',combined)
    ids=set(reused);active=[r for r in combined if r['question_id'] in ids]
    write_json(ROOT/'tool_verification.json',dict(status='complete_for_current_accepted_subset',questions=len(active),total_records=len(combined),obsolete_records=len(c['obsolete_ids']),inputs_sha256=c['inputs_sha256'],backend=c['backend'],records_sha256=sha256(ROOT/'observations.jsonl'),run=str(out.resolve()),modes=dict(Counter(r['observation']['execution_mode'] for r in active)),statuses=dict(Counter(r['observation']['status'] for r in active)),evidence_verified=False))
    write_json(out/'publication.json',dict(status='published',new=len(new),current_questions=len(active),obsolete_preserved=c['obsolete_ids'],records_sha256=sha256(ROOT/'observations.jsonl')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','publish']);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();out=Path(a.out).resolve()
    if a.action=='prepare':prepare(out,a.smoke)
    elif a.action=='run':run(out)
    else:publish(out)
