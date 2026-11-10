"""Complete 774 failed observations using API grounding and real CPU-only pose.

Usage: PYTHONPATH=src python scripts/annotation/recover_pipeline_tools_api.py
 prepare|candidates|select|render|audit|report|publish --out RUN --scope smoke|full.
Reuses frozen V5 IO/quality checks, adds an explicit versioned localization backend.
No GPU, long CPU detector fallback, old review coordinates or label updates.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import time
from PIL import Image
import numpy as np
import recover_pipeline_tools as base
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from mirrorframe.tool_recovery_v5 import parse_kind,joint_valid,contact_sheet
from mirrorframe.api_grounding_recovery import ground,GROUND_PROMPT,selected_tool

VERSION='tool_recovery_v6_api'
base.SOURCES+=['scripts/annotation/recover_pipeline_tools_api.py','src/mirrorframe/api_grounding_recovery.py']
base.selected_tool=selected_tool


def prepare(a):
    base.prepare(a);out=Path(a.out).resolve();c=json.loads((out/'config.json').read_text())
    if a.scope=='smoke':
        packet=read_jsonl(out/'packet.jsonl')[:8];write_jsonl(out/'packet.jsonl',packet)
        c['queries']=len(packet);c['bindings'][str(out/'packet.jsonl')]=sha256(out/'packet.jsonl')
    c.update(version=VERSION,gpu=None,device='RTMW CPU; localization at configured API',grounding_prompt=GROUND_PROMPT,
        method='fresh API-only grounding + real RTMW CPU + independent API rendered-output check',
        resource_reason='All four GPUs occupied; no shared GPU authorization assumed; no DINO CPU fallback',
        scope_change='Fresh tool inference boxes, NOT old annotation/review geometry; not comparable to DINO-only V3 as an isolated query change')
    if a.reuse_localizations_from:
        previous=Path(a.reuse_localizations_from).resolve();pc=json.loads((previous/'config.json').read_text())
        for key in ('model','base_url','grounding_prompt','temperature','api_max_tokens'):assert pc[key]==c[key],key
        old_packet={r['question_id']:r for r in read_jsonl(previous/'packet.jsonl')};new_packet={r['question_id']:r for r in read_jsonl(out/'packet.jsonl')}
        records=read_jsonl(previous/'localizations.jsonl');assert len(records)==len(old_packet) and len({r['question_id'] for r in records})==len(old_packet)
        for q in old_packet:assert q in new_packet and old_packet[q]==new_packet[q]
        c['reuse_localizations_from']=str(previous)
        for name in ('config.json','packet.jsonl','localizations.jsonl'):c['bindings'][str(previous/name)]=sha256(previous/name)
    write_json(out/'config.json',c);base.status(out,'prepare','complete',records=c['queries'])


def candidates(out,c,cfg):
    packet=read_jsonl(out/'packet.jsonl');start=time.monotonic()
    def work(row):
        if sha256(row['image'])!=row['image_sha256']:raise ValueError('changed image')
        return dict(question_id=row['question_id'],**base.retry(lambda:ground(cfg,row['image'],row['question'])))
    proposals={};n=0
    if c.get('reuse_localizations_from'):
        proposals={r['question_id']:dict(r,api_reused=True,reuse_run=c['reuse_localizations_from']) for r in read_jsonl(Path(c['reuse_localizations_from'])/'localizations.jsonl') if r['result']['status']=='ok'}
    with (out/'localizations.jsonl').open('x') as f,ThreadPoolExecutor(max_workers=4) as pool:
        for r in proposals.values():f.write(json.dumps(r,ensure_ascii=False)+'\n');n+=1
        f.flush()
        jobs=[pool.submit(work,row) for row in packet if row['question_id'] not in proposals]
        for job in as_completed(jobs):
            r=job.result();proposals[r['question_id']]=r;f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();n+=1
            base.status(out,'candidates','running',subphase='api_localization',records=n,total=len(packet));print('ground',n,r['result']['status'],flush=True)
    if sha256(c['pose']['path'])!=c['pose']['sha256']:raise ValueError('pose identity changed')
    write_json(out/'model_identity.json',{'pose':c['pose'],'localization_api':dict(model=c['model'],base_url=c['base_url']),'gpu_used':False})
    # Same thread-limited ONNX runtime setup as the accepted fixed tool, without DINO.
    import onnxruntime as ort
    import cv2
    from rtmlib import RTMPose
    cv2.setNumThreads(2);original=ort.InferenceSession
    def limited(*args,**kwargs):
        options=kwargs.pop('sess_options',None) or ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        return original(*args,sess_options=options,**kwargs)
    ort.InferenceSession=limited
    try:pose=RTMPose(c['pose']['path'],model_input_size=(192,256),to_openpose=False,backend='onnxruntime',device='cpu')
    finally:ort.InferenceSession=original
    pose_start=time.monotonic();n=0
    with (out/'candidates.jsonl').open('x') as f:
        for row in packet:
            q=row['question_id'];proposal=proposals[q];result=proposal['result'];kind,family=parse_kind(row['question']);owners=[];cs=[];calls=[]
            with Image.open(row['image']) as im:
                im=im.convert('RGB');w,h=im.size
                if result['status']=='ok' and result['value']['supported']:
                    v=result['value'];scale=lambda b:[float(x)*(w if i%2==0 else h)/1000 for i,x in enumerate(b)]
                    owner=scale(v['owner_box']);target=scale(v['target_box']);ratio=(target[2]-target[0])*(target[3]-target[1])/max(1,(owner[2]-owner[0])*(owner[3]-owner[1]))
                    raw=None;indices=(11,12) if family=='hip' else (5,6)
                    x1,y1,x2,y2=owner;dx=(x2-x1)*.1;dy=(y2-y1)*.1
                    expanded=[max(0,x1-dx),max(0,y1-dy),min(w,x2+dx),min(h,y2+dy)]
                    for box in (owner,expanded):
                        t=time.monotonic();call=dict(tool='rtmw_pose',box=box);calls.append(call)
                        try:
                            pts,sc=pose(np.array(im)[:,:,::-1].copy(),bboxes=[box]);points=pts[0].tolist();scores=sc[0].tolist();raw=dict(points=points,scores=scores,box=box);call['status']='ok'
                            if all(joint_valid(points,scores,j,w,h) for j in indices):break
                        except Exception as exc:call.update(status='error',error=repr(exc))
                        finally:call['seconds']=time.monotonic()-t
                    owners=[dict(box=owner,score=None,origin='fresh_api_grounding_prediction',raw_pose=raw,anchor_family=family)]
                    if ratio<=(.7 if kind in ('arm','leg') else .3):cs=[dict(id='C001',box=target,score=None,origin='fresh_api_grounding_prediction',owner_index=0)]
                record=dict(kind=kind,family=family,owners=owners,candidates=cs,calls=calls,actual_tool=True,is_gold=False,backend=VERSION,localization_source=str(out/'localizations.jsonl'))
                sheet=out/'candidates'/('sheet_'+q+'.jpg');contact_sheet(im,record,sheet)
            rec=dict(question_id=q,image_sha256=row['image_sha256'],question_version=row['question_version'],record=record,sheet=str(sheet),sheet_sha256=sha256(sheet),physical_cache_hit=False)
            f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush();n+=1
            base.status(out,'candidates','running',subphase='cpu_pose',records=n,total=len(packet));print('pose',n,len(cs),flush=True)
    base.status(out,'candidates','complete',records=n,unique_computations=n,worker_seconds=time.monotonic()-start,cpu_pose_seconds=time.monotonic()-pose_start,gpu_used=False,sha256=sha256(out/'candidates.jsonl'),localizations_sha256=sha256(out/'localizations.jsonl'))


def selections(out):
    can=base.prior(out,'candidates','candidates.jsonl');proposals={r['question_id']:r for r in read_jsonl(out/'localizations.jsonl')}
    status=json.loads((out/'candidates_status.json').read_text());assert sha256(out/'localizations.jsonl')==status['localizations_sha256']
    rows=[]
    for c in can:
        q=c['question_id'];p=proposals[q];cs=c['record']['candidates']
        rows.append(dict(question_id=q,result=dict(status='ok',value=dict(candidate_id=cs[0]['id'] if cs else None,reason='Actual fresh API grounding prediction; original errors/unsupported retained in localizations')),attempts=p['attempts']))
    with (out/'selections.jsonl').open('x') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    base.status(out,'select','complete',records=len(rows),sha256=sha256(out/'selections.jsonl'))


def report(out,c):
    base.report(out,c);p=out/'summary.json';s=json.loads(p.read_text());s['localization_and_cpu_pose_status']=s.pop('gpu_status');s['version']=VERSION;s['gpu_used']=False
    localizations=read_jsonl(out/'localizations.jsonl');audits=read_jsonl(out/'audits.jsonl')
    actual=[a for r in localizations if not r.get('api_reused') for a in r['attempts']]+[a for r in audits for a in r['attempts']]
    s.update(reused_localizations=sum(bool(r.get('api_reused')) for r in localizations),physical_api_requests=len(actual),physical_reported_tokens=sum(a.get('raw',{}).get('usage',{}).get('total_tokens',0) or 0 for a in actual))
    write_json(p,s)


def publish(out,c):
    if c['scope']!='full':raise ValueError('full run required')
    ds={r['question_id']:r for r in base.prior(out,'report','decisions.jsonl')};gen={r['question_id']:r for r in base.prior(out,'render','generated.jsonl')}
    dest=Path('data/annotations/pipeline_1k_tool_recovery_v6_api');dest.mkdir(exist_ok=False)
    rows=read_jsonl(base.ROOT/'inputs.jsonl');old={r['question_id']:r for r in read_jsonl(base.ROOT/'observations.jsonl')};outrows=[];assert len(ds)==774
    for row in rows:
        q=row['question_id'];original=old[q]
        if q not in ds:
            assert original['observation']['status']=='ok';outrows.append(original);continue
        assert original['observation']['status']!='ok';d=ds[q];g=gen[q]
        ob=dict(status='ok',failure_kind=None,execution_mode='actual_v6_api_grounding_and_check',tool=g['tool'],view=g['view'],quality_status='api_passed',evidence_verified=False) if d['outcome']=='api_passed' else dict(original['observation'],recovery_failure=d['outcome'])
        outrows.append(dict(original,observation=ob,recovery=dict(version=VERSION,run=str(out),decision=d['outcome'],original_observation_sha256=sha256(base.ROOT/'observations.jsonl'),human_review=None,evidence_verified=False)))
    write_jsonl(dest/'observations.jsonl',outrows);passed=sum(d['outcome']=='api_passed' for d in ds.values())
    assert len(outrows)==2600 and sum(r['observation']['status']=='ok' for r in outrows)==1826+passed
    write_json(dest/'manifest.json',dict(status='complete',version=VERSION,run=str(out),queries=2600,original_success_preserved=1826,attempted=774,api_passed_recoveries=passed,remaining_unavailable=774-passed,
        inputs=str((base.ROOT/'inputs.jsonl').resolve()),inputs_sha256=sha256(base.ROOT/'inputs.jsonl'),supervision=str((base.ROOT/'supervision.jsonl').resolve()),supervision_sha256=sha256(base.ROOT/'supervision.jsonl'),observations_sha256=sha256(dest/'observations.jsonl'),original_observations_sha256=sha256(base.ROOT/'observations.jsonl'),protocol_sha256=sha256(out/'config.json'),evidence_verified=False,independent_final=False,
        deployment='Fresh API grounding plus RTMW CPU plus independent API output check; all costs required; not a DINO-only tool. Non-pass uses original-image fallback.'))
    base.status(out,'publish','complete',manifest=str(dest/'manifest.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','candidates','select','render','audit','report','publish']);p.add_argument('--out',required=True);p.add_argument('--scope',choices=['smoke','full'],default='smoke');p.add_argument('--reuse-localizations-from');p.add_argument('--env',default='/root/nas/spatialframe/.env');a=p.parse_args()
    if a.action=='prepare':prepare(a)
    else:
        out=Path(a.out).resolve();c,cfg=base.bound(out,a.env)
        try:
            base.status(out,a.action,'running',records=0)
            if a.action=='candidates':candidates(out,c,cfg)
            elif a.action=='select':selections(out)
            elif a.action=='render':base.rendering(out)
            elif a.action=='audit':base.network(out,c,cfg,'audit')
            elif a.action=='report':report(out,c)
            else:publish(out,c)
        except BaseException as exc:base.status(out,a.action,'failed',error=type(exc).__name__+': '+str(exc));raise
