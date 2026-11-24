"""Replicate the frozen animal blind-pose pilot on its 610 disjoint training sources.

Use animal_blind_replication.py RUN prepare|collect|score. Public source/target
snapshots precede collection, and the 610 predictions precede labels. The 674-row
public evidence export includes the earlier frozen pilot without repeat requests.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

import animal_blind_pose as pilot
from mirrorframe.io import read_jsonl, sha256
from mirrorframe import pipeline_full as core
from mirrorframe.annotation_transport import transport_image


PILOT=Path('artifacts/runs/animal_blind_pose_20261124T165558Z_pengxingchen-91')
ORDER='7ab276f4bba47d46098c8ff16777d59b1aad03d21135c098d5dbfeb131639670'
read=pilot.read
atomic=core.atom


def sources():
    return dict(pilot.identities(), **{
        str(Path(__file__).resolve()):sha256(__file__),
        str((PILOT/'predictions.json').resolve()):sha256(PILOT/'predictions.json'),
        str((PILOT/'queue.json').resolve()):sha256(PILOT/'queue.json'),
        str((PILOT/'protocol.json').resolve()):sha256(PILOT/'protocol.json')})


def remaining(metadata, pilot_rows):
    pilot_ids={r['id'] for r in pilot_rows}
    if len(pilot_ids)!=64:
        raise ValueError('pilot source count')
    rows=[r for r in metadata.values() if r['category']=='animal' and len(r['options'])==4 and r['id'] not in pilot_ids]
    rows.sort(key=lambda r:(hashlib.sha256(('20260920:'+r['image_sha256']).encode()).hexdigest(),r['id']))
    for field in ('source_group','image_sha256'):
        seen={r[field] for r in rows}
        if len(seen)!=610 or seen & {r[field] for r in pilot_rows}:
            raise ValueError('replication overlaps prior panel')
    digest=hashlib.sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest()
    if len(rows)!=610 or digest!=ORDER:
        raise ValueError('preregistered replication queue differs')
    return rows


def prepare(run):
    config=pilot.checked_config()
    old=read(PILOT/'protocol.json'); previous=read(PILOT/'predictions_freeze.json')
    if (old['model'],old['base_url'],old['prompt'],old['text'])!=(config['VLM_MODEL'],config['VLM_BASE_URL'],pilot.PROMPT,pilot.TEXT):
        raise ValueError('initial pilot identity')
    if old['queue']!=sha256(PILOT/'queue.json') or previous['predictions']!=sha256(PILOT/'predictions.json'):
        raise ValueError('initial pilot freeze')
    public={r['id']:r for r in read_jsonl(pilot.TRAIN/'train_inputs.jsonl')}
    metadata={r['id']:r for r in read(pilot.GAIN/'train_input.json')}
    refs={r['id']:r for r in read(pilot.SEMANTIC/'train_inputs.json')}
    tools={r['id']:r for r in read_jsonl(pilot.TRAJ/'queue.jsonl')}
    if len(public)!=2247 or set(public)!=set(metadata) or set(public)!=set(refs) or set(tools)!=set(public):
        raise ValueError('reference training release')
    rows=[]
    for m in remaining(metadata,read(PILOT/'queue.json')):
        key=m['id'];p=public[key];ref=refs[key]
        if any(m[k]!=p[k] for k in ('image','question','options')) or ref['options']!=m['options'] or ref['source_group']!=m['source_group']:
            raise ValueError('frozen question or reference mismatch')
        if sha256(m['image'])!=m['image_sha256']:
            raise ValueError('source bytes changed')
        try:
            box,reason,files=pilot.fetch_target(m,tools[key],config,run)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            box=None;reason='binding_failed:'+str(exc);files={}
        tx=transport_image(m['image'],run/'transport')[0] if box is not None else None
        rows.append(dict(id=key,source_group=m['source_group'],image=m['image'],image_sha256=m['image_sha256'],
            transport=tx,transport_sha256=sha256(tx) if tx else None,question_sha256=core.digest(m['question']),
            options=m['options'],direct=ref['direct'],parent=ref['parent'],box=box,target_status=reason,tool_files=files))
    pilot.immutable(run/'queue.json',rows)
    pilot.immutable(run/'protocol.json',dict(version='replication_610',queue=sha256(run/'queue.json'),ordered_ids_sha256=ORDER,
        bindings=sources(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        eligible=sum(r['box'] is not None for r in rows),n=610,pilot_n=64,model=config['VLM_MODEL'],
        base_url=config['VLM_BASE_URL'],prompt=pilot.PROMPT,text=pilot.TEXT,workers=4,attempt_limit=3,seed=20260920,
        method='Same named foot inside audited visible target; no visible target means no landmark request',
        evidence_verified=False))
    print('prepared',len(rows),Counter(r['target_status'] for r in rows),flush=True)


def observe(row,cfg,api):
    key=row['id'];points={};rec_hash=None;action=None
    if row['box'] is None:
        status='not_requested_no_eligible_target';reason=row['target_status']
    else:
        tx=row['transport']
        if sha256(tx)!=row['transport_sha256']:
            raise ValueError('changed transmission bytes')
        result=api.call(key,'blind_pose',{'image':tx},pilot.PROMPT,images=[tx],text=pilot.TEXT)
        binding=core.digest(dict(text=pilot.TEXT,prompt=pilot.PROMPT,images=[row['transport_sha256']],model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL']))
        if result['binding']!=binding:
            raise ValueError('blind request identity')
        rec_hash=sha256(api.run/'items'/key/'blind_pose.json');status='technical_error';reason='pose_technical_error'
        if result['status']=='ok':
            try:
                points=pilot.pose_points(result['value'])
                status='ok' if points else 'no_visible_named_landmarks'
                action,reason=pilot.match(points,row['box'],row['options'])
            except ValueError as exc:
                reason=str(exc);status='invalid_pose_schema'
    return dict(id=key,source_group=row['source_group'],image_sha256=row['image_sha256'],target_status=row['target_status'],
            pose_status=status,points=points,match=action,reason=reason,direct=row['direct'],parent=row['parent'],
            augmented_direct=row['direct'] if action is None else action,augmented_parent=row['parent'] if action is None else action,
            receipt_sha256=rec_hash)


def features(row,pred,stage):
    """Allow-listed deployable evidence fields for matched downstream training views."""
    action=pred['match']
    return dict(id=row['id'],stage=stage,source_group=row['source_group'],image_sha256=row['image_sha256'],
        question_sha256=row['question_sha256'],target_box=row['box'],target_status=row['target_status'],
        pose_status=pred['pose_status'],paw_centers=pred['points'],unique_match_option=action,
        matched_anatomy=pilot.option_identity(row['options'][action]) if action is not None else None,
        pose_receipt_sha256=pred['receipt_sha256'],target_record_hashes=row['tool_files'],evidence_verified=False)


def collect(run):
    cfg=pilot.checked_config();proto=read(run/'protocol.json')
    if sources()!=proto['bindings'] or sha256(run/'queue.json')!=proto['queue']:
        raise ValueError('runtime identities do not match freeze')
    rows=read(run/'queue.json');api=core.Api(cfg,run);ledger={}
    def job(row):
        key=row['id'];dest=run/'blind'/(key+'.json')
        # Cached receipts are verified by the original Api binding on every resume.
        result=observe(row,cfg,api);pilot.immutable(dest,result)
        return result
    def status(stage):
        atomic(run/'status.json',dict(stage=stage,completed=len(ledger),total=610,status='running',utc=pilot.timestamp()))
    status('collect')
    # Stage states, including pure local fallback, can be recovered after circuit breaks.
    # Keep no more than four outstanding jobs, so an open circuit stops dispatch promptly.
    jobs=iter(rows)
    with ThreadPoolExecutor(max_workers=4) as pool:
        active={}
        def submit_one():
            row=next(jobs,None)
            if row is not None:
                active[pool.submit(job,row)]=row['id']
        for _ in range(4):
            submit_one()
        while active:
            future=next(as_completed(active))
            key=active.pop(future);ledger[key]=future.result()
            if len(ledger)%20==0:
                status('collect');print('completed',len(ledger),flush=True)
            if not api.stop.is_set():
                submit_one()
    if len(ledger)!=610:
        raise RuntimeError('service circuit open; preserved all receipts and partial blind predictions')
    predictions=[ledger[r['id']] for r in rows]
    pilot.immutable(run/'predictions.json',predictions)
    initial=read(PILOT/'predictions.json');initial_rows=read(PILOT/'queue.json')
    public=[features(r,p,'pilot64') for r,p in zip(initial_rows,initial)]
    public.extend(features(r,p,'replication610') for r,p in zip(rows,predictions))
    if len({r['id'] for r in public})!=674 or len({r['source_group'] for r in public})!=674:
        raise ValueError('combined inventory overlaps')
    pilot.immutable(run/'public_evidence.json',public)
    frozen=run/'predictions_freeze.json'
    if not frozen.exists():
        atomic(frozen,dict(utc=pilot.timestamp(),replication=sha256(run/'predictions.json'),pilot=sha256(PILOT/'predictions.json'),
                           protocol=sha256(run/'protocol.json'),public_evidence=sha256(run/'public_evidence.json'),rows=610))
    print('FROZEN',sha256(run/'predictions.json'),flush=True)


def metrics(rows):
    if len(rows)!=len({r['source_group'] for r in rows}):
        raise ValueError('group bootstrap requires unique sources in this panel')
    method={}
    for name in ('parent','direct'):
        before=np.array([r[name]==r['gold'] for r in rows])
        after=np.array([r['augmented_'+name]==r['gold'] for r in rows])
        delta=after.astype(int)-before
        rng=np.random.default_rng(20260920);n=len(rows)
        ci=np.quantile(delta[rng.integers(n,size=(2000,n))].mean(1)*100,[.025,.975])
        method[name]=dict(before=int(before.sum()),after=int(after.sum()),fix=int((delta>0).sum()),harm=int((delta<0).sum()),
            pp=float(delta.mean()*100),ci95_pp=ci.tolist())
    matched=[r for r in rows if r['match'] is not None]
    return dict(rows=len(rows),sources=len({r['source_group'] for r in rows}),eligible=sum(r['target_status']=='visible_target' for r in rows),
        match_total=len(matched),match_correct=sum(r['match']==r['gold'] for r in matched),comparisons=method,
        pose_status=dict(Counter(r['pose_status'] for r in rows)),dispositions=dict(Counter(r['reason'] for r in rows)))


def score(run):
    frozen=read(run/'predictions_freeze.json')
    bindings=[(run/'predictions.json','replication'),(PILOT/'predictions.json','pilot'),(run/'protocol.json','protocol'),
              (run/'public_evidence.json','public_evidence')]
    if frozen['rows']!=610 or not all(sha256(p)==frozen[name] for p,name in bindings):
        raise ValueError('predictions changed after freeze')
    official=pilot.TRAIN/'train_gold.jsonl'
    gold={r['id']:'ABCD'.index(r['answer']) for r in read_jsonl(official)}
    def with_gold(path):
        return [dict(r,gold=gold[r['id']]) for r in read(path)]
    rep=with_gold(run/'predictions.json');initial=with_gold(PILOT/'predictions.json')
    pilots=read(PILOT/'metrics.json')
    attempts=[read(p) for p in (run/'items').glob('*/blind_pose_attempts/*.json')]
    usage=Counter()
    for a in attempts:
        usage.update({k:v for k,v in a.get('raw',{}).get('usage',{}).items() if isinstance(v,int)})
    result=dict(replication=metrics(rep),combined=metrics(initial+rep),train_labels=sha256(official),
      replication_cost=dict(unique_request_images=len(list((run/'items').glob('*/blind_pose.json'))),
        attempts=len(attempts),status_codes=dict(Counter(str(a.get('http_status')) for a in attempts)),
        usage=dict(usage),component_request_seconds=sum(a.get('seconds',0) for a in attempts)),
      pilot_cost=dict(attempts=pilots['api_attempts'],usage=pilots['usage'],component_request_seconds=pilots['request_seconds']),
      evidence_verified=False)
    pilot.immutable(run/'metrics.json',result);pilot.immutable(run/'scored_replication.json',rep)
    atomic(run/'status.json',dict(status='complete',stage='scored',utc=pilot.timestamp()))
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('stage',choices=['prepare','collect','score'])
    args=parser.parse_args();run=args.run.resolve()
    with core.exclusive(run):
        try:
            {'prepare':prepare,'collect':collect,'score':score}[args.stage](run)
        except Exception as exc:
            atomic(run/'status.json',dict(stage=args.stage,status='failed',error=type(exc).__name__+': '+str(exc),utc=pilot.timestamp()))
            raise
