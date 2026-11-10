"""Recover all frozen pipeline failures through real candidates and API selection.

Usage: PYTHONPATH=src python scripts/annotation/recover_pipeline_tools.py
 prepare|candidates|select|render|audit|report|publish --out RUN [--scope smoke|full].
Phases are exclusive, raw failures retained. Publish writes a NEW observation set,
never edits the frozen V3 dataset or labels. Network phases use four workers.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import gzip
import html
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from PIL import Image
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from mirrorframe.vlm_review_api import load_config
from mirrorframe.tool_recovery_v5 import parse_kind,contact_sheet,select,selected_tool,SELECT_PROMPT
from mirrorframe.tool_recovery_v4 import audit,AUDIT_PROMPT
from mirrorframe.visual_assistance import render

ROOT=Path('data/annotations/pipeline_1k_v1')
GPU='GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2'
SOURCES=['scripts/annotation/recover_pipeline_tools.py','src/mirrorframe/tool_recovery_v5.py','src/mirrorframe/tool_recovery_v4.py','src/mirrorframe/vlm_review_api.py','src/mirrorframe/fixed_tools.py','src/mirrorframe/visual_assistance.py','src/mirrorframe/geometry.py']


def status(out,phase,state,**extra):
    write_json(out/(phase+'_status.json'),dict(status=state,host=socket.gethostname(),pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**extra))


def prepare(a):
    out=Path(a.out).resolve()
    if out.exists():raise ValueError('new run directory required')
    rows=read_jsonl(ROOT/'inputs.jsonl');obs={r['question_id']:r for r in read_jsonl(ROOT/'observations.jsonl')}
    failed=[r for r in rows if obs[r['question_id']]['observation']['status']!='ok'];assert len(failed)==774
    if a.scope=='smoke':
        ids={r['question_id'] for r in read_jsonl('artifacts/tool_repair_v4_pilot/packet.jsonl')}
        failed=[r for r in failed if r['question_id'] in ids];assert len(failed)==38 and all(r['split']=='train' for r in failed)
    fields=('question_id','question_version','question','image','image_sha256','split','pair_id','source_group','frame')
    packet=[{k:r[k] for k in fields} for r in failed]
    for r in packet:parse_kind(r['question'])
    out.mkdir(parents=True);write_jsonl(out/'packet.jsonl',packet)
    cfg=load_config(a.env);res=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    paths=[Path(p) for p in SOURCES]+[ROOT/'inputs.jsonl',ROOT/'observations.jsonl',ROOT/'supervision.jsonl',out/'packet.jsonl']
    for p in SOURCES:(out/Path(p).name).write_bytes(Path(p).read_bytes())
    write_json(out/'config.json',dict(version='tool_recovery_v5',scope=a.scope,queries=len(packet),created_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        bindings={str(p.resolve()):sha256(p) for p in paths},model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],gpu=GPU,grounding=res['grounding'],pose=res['pose'],api_workers=4,api_attempts=2,
        selector_prompt=SELECT_PROMPT,audit_prompt=AUDIT_PROMPT,temperature=0,api_max_tokens=1800,
        method='DINO/RTMW candidates + API ID selection + separate API quality check; audit rejection returns original image',
        evidence_verified=False,independent_final=False,labels_unchanged=True))
    status(out,'prepare','complete',records=len(packet));print(out,flush=True)


def bound(out,env):
    c=json.loads((out/'config.json').read_text());cfg=load_config(env)
    for p,h in c['bindings'].items():
        if sha256(p)!=h:raise ValueError('bound file changed: '+p)
    if cfg['VLM_MODEL']!=c['model'] or cfg['VLM_BASE_URL']!=c['base_url']:raise ValueError('API identity changed')
    return c,cfg


def prior(out,phase,file):
    s=json.loads((out/(phase+'_status.json')).read_text())
    if s['status']!='complete' or sha256(out/file)!=s['sha256']:raise ValueError('incomplete or changed '+phase)
    return read_jsonl(out/file)


def candidate_run(out,c):
    from mirrorframe.tool_recovery_v5 import CandidateLocator
    memory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    found=[int(x.split(',')[1]) for x in memory.splitlines() if x.split(',')[0].strip()==c['gpu']]
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if len(found)!=1 or found[0]>200 or any(x.split(',')[0].strip()==c['gpu'] for x in apps.splitlines()):raise RuntimeError('GPU unavailable; no waiter/substitution')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=c['gpu']:raise ValueError('GPU environment mismatch')
    if sha256(c['pose']['path'])!=c['pose']['sha256']:raise ValueError('pose hash mismatch')
    write_json(out/'model_identity.json',{str(p):sha256(p) for p in Path(c['grounding']).iterdir() if p.is_file()})
    start=time.monotonic();locator=CandidateLocator(c['grounding'],c['pose']['path'],device='cuda:0');cache={};records=0
    with (out/'candidates.jsonl').open('x') as stream:
        for row in read_jsonl(out/'packet.jsonl'):
            if sha256(row['image'])!=row['image_sha256']:raise ValueError('image changed')
            kind,family=parse_kind(row['question']);key=(row['image_sha256'],kind,family)
            with Image.open(row['image']) as im:
                im=im.convert('RGB');cached=key in cache
                if not cached:cache[key]=locator.candidates(im,kind,family)
                record=cache[key];sheet=out/'candidates'/('sheet_'+row['question_id']+'.jpg')
                contact_sheet(im,record,sheet)
            rec=dict(question_id=row['question_id'],image_sha256=row['image_sha256'],question_version=row['question_version'],record=record,sheet=str(sheet),sheet_sha256=sha256(sheet),physical_cache_hit=cached)
            stream.write(json.dumps(rec,ensure_ascii=False)+'\n');stream.flush();records+=1
            status(out,'candidates','running',records=records);print('candidates',records,len(record['candidates']),flush=True)
    status(out,'candidates','complete',records=records,unique_computations=len(cache),worker_seconds=time.monotonic()-start,sha256=sha256(out/'candidates.jsonl'))


def retry(fn):
    attempts=[]
    for i in range(2):
        r=fn();attempts.append(r)
        if r['status']=='ok':break
        if i==0:time.sleep(1)
    return dict(result=r,attempts=attempts)


def network(out,c,cfg,phase):
    packet={r['question_id']:r for r in read_jsonl(out/'packet.jsonl')}
    if phase=='select':items=prior(out,'candidates','candidates.jsonl')
    else:items=[x for x in prior(out,'render','generated.jsonl') if x['tool']['status']=='ok']
    def work(item):
        row=packet[item['question_id']]
        if sha256(row['image'])!=row['image_sha256']:raise ValueError('changed image')
        if phase=='select':
            if sha256(item['sheet'])!=item['sheet_sha256']:raise ValueError('changed sheet')
            ids=[x['id'] for x in item['record']['candidates']]
            response=retry(lambda:select(cfg,row['image'],row['question'],item['sheet'],ids)) if ids else dict(result=dict(status='unavailable',error='no_real_candidates'),attempts=[])
        else:
            v=item['view']
            if sha256(v['image'])!=v['image_sha256']:raise ValueError('changed view')
            response=retry(lambda:audit(cfg,row['image'],v['image'],row['question']))
        return dict(question_id=row['question_id'],**response)
    name='selections.jsonl' if phase=='select' else 'audits.jsonl';n=0
    with (out/name).open('x') as stream,ThreadPoolExecutor(max_workers=c['api_workers']) as pool:
        jobs=[pool.submit(work,item) for item in items]
        for f in as_completed(jobs):
            r=f.result();stream.write(json.dumps(r,ensure_ascii=False)+'\n');stream.flush();n+=1
            status(out,phase,'running',records=n,total=len(items));print(phase,n,r['result']['status'],flush=True)
    status(out,phase,'complete',records=n,sha256=sha256(out/name))


def rendering(out):
    candidates={r['question_id']:r for r in prior(out,'candidates','candidates.jsonl')};selections={r['question_id']:r for r in prior(out,'select','selections.jsonl')};n=0
    with (out/'generated.jsonl').open('x') as f:
        for row in read_jsonl(out/'packet.jsonl'):
            q=row['question_id'];choice=selections[q]['result'];selected=choice.get('value',{}).get('candidate_id') if choice['status']=='ok' else None
            with Image.open(row['image']) as im:
                im=im.convert('RGB');tool=selected_tool(candidates[q]['record'],selected,im.size)
                view=render(im,tool,'V3',out/'views'/(q+'.png'))
                if view['fallback'] and tool['status']=='ok':tool.update(status='unavailable',failure_kind='render_failed')
            f.write(json.dumps(dict(question_id=q,tool=tool,view=view),ensure_ascii=False)+'\n');f.flush();n+=1
    status(out,'render','complete',records=n,sha256=sha256(out/'generated.jsonl'))


def report(out,c):
    packet=read_jsonl(out/'packet.jsonl');can=prior(out,'candidates','candidates.jsonl');sel=prior(out,'select','selections.jsonl');gen=prior(out,'render','generated.jsonl');aud=prior(out,'audit','audits.jsonl')
    assert len(packet)==len(can)==len(sel)==len(gen)==c['queries']
    ids={r['question_id'] for r in packet}
    assert all({r['question_id'] for r in a}==ids for a in (can,sel,gen))
    assert {r['question_id'] for r in aud}=={r['question_id'] for r in gen if r['tool']['status']=='ok'}
    aa={r['question_id']:r['result'] for r in aud};gg={r['question_id']:r for r in gen}
    counts=Counter();by_split={};by_frame={};details=[];api_attempts=[a for x in sel+aud for a in x['attempts']]
    for row in packet:
        q=row['question_id'];g=gg[q];a=aa.get(q,{})
        outcome='api_passed' if a.get('status')=='ok' and a['value']['verdict']=='pass' else 'api_'+a['value']['verdict'] if a.get('status')=='ok' else 'audit_error' if q in aa else g['tool']['failure_kind']
        counts[outcome]+=1;by_split.setdefault(row['split'],Counter())[outcome]+=1;by_frame.setdefault(row['frame'],Counter())[outcome]+=1
        details.append(dict(question_id=q,outcome=outcome,operational_status=g['tool']['status'],audit=a.get('value'),view=g['view'],evidence_verified=False))
    write_jsonl(out/'decisions.jsonl',details)
    summary=dict(scope=c['scope'],queries=len(packet),operational_ok=sum(x['tool']['status']=='ok' for x in gen),outcomes=dict(counts),by_split=by_split,by_frame=by_frame,
        api_requests=len(api_attempts),api_errors=sum(a['status']!='ok' for a in api_attempts),reported_tokens=sum(a.get('raw',{}).get('usage',{}).get('total_tokens',0) or 0 for a in api_attempts),api_seconds=sum(a['seconds'] for a in api_attempts),
        physical_component_calls=sum(len(x['record']['calls']) for x in can if not x['physical_cache_hit']),deployment_component_calls=sum(len(x['record']['calls']) for x in can),
        gpu_status=json.loads((out/'candidates_status.json').read_text()),evidence_verified=False,independent_final=False,
        note='API-assisted quality-gated tool; API pass is not human truth or measured answer gain. All original questions retained.')
    write_json(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    status(out,'report','complete',records=len(details),sha256=sha256(out/'decisions.jsonl'))


def publish(out,c):
    if c['scope']!='full':raise ValueError('only complete full run may publish')
    decisions=prior(out,'report','decisions.jsonl');ds={r['question_id']:r for r in decisions};gen={r['question_id']:r for r in prior(out,'render','generated.jsonl')}
    dest=Path('data/annotations/pipeline_1k_tool_recovery_v5');dest.mkdir(exist_ok=False)
    rows=read_jsonl(ROOT/'inputs.jsonl');old={r['question_id']:r for r in read_jsonl(ROOT/'observations.jsonl')};result=[]
    assert len(ds)==774
    for row in rows:
        q=row['question_id'];original=old[q]
        if q not in ds:
            assert original['observation']['status']=='ok';result.append(original);continue
        assert original['observation']['status']!='ok'
        d=ds[q];g=gen[q]
        if d['outcome']=='api_passed':
            ob=dict(status='ok',failure_kind=None,execution_mode='actual_v5_api_selected_and_checked',tool=g['tool'],view=g['view'],quality_status='api_passed',evidence_verified=False)
        else:
            ob=dict(original['observation'],recovery_failure=d['outcome'])
        r=dict(original,observation=ob,recovery=dict(version='v5',run=str(out),decision=d['outcome'],original_observation_sha256=sha256(ROOT/'observations.jsonl'),human_review=None,evidence_verified=False));result.append(r)
    write_jsonl(dest/'observations.jsonl',result)
    passed=sum(x['outcome']=='api_passed' for x in decisions)
    assert len(result)==2600 and sum(r['observation']['status']=='ok' for r in result)==1826+passed
    write_json(dest/'manifest.json',dict(status='complete',run=str(out),queries=2600,original_success_preserved=1826,attempted=774,api_passed_recoveries=passed,remaining_unavailable=774-passed,
        inputs=str((ROOT/'inputs.jsonl').resolve()),inputs_sha256=sha256(ROOT/'inputs.jsonl'),supervision=str((ROOT/'supervision.jsonl').resolve()),supervision_sha256=sha256(ROOT/'supervision.jsonl'),observations_sha256=sha256(dest/'observations.jsonl'),
        original_observations_sha256=sha256(ROOT/'observations.jsonl'),protocol_sha256=sha256(out/'config.json'),evidence_verified=False,independent_final=False,
        deployment='API ID selection AND API rendered-output check are required; do not claim a DINO-only tool or free offline review. Review rejects remain original-image fallback.'))
    status(out,'publish','complete',manifest=str(dest/'manifest.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','candidates','select','render','audit','report','publish']);p.add_argument('--out',required=True);p.add_argument('--scope',choices=['smoke','full'],default='smoke');p.add_argument('--env',default='/root/nas/spatialframe/.env');a=p.parse_args()
    if a.action=='prepare':prepare(a)
    else:
        out=Path(a.out).resolve();c,cfg=bound(out,a.env)
        try:
            status(out,a.action,'running',records=0)
            if a.action=='candidates':candidate_run(out,c)
            elif a.action in ('select','audit'):network(out,c,cfg,a.action)
            elif a.action=='render':rendering(out)
            elif a.action=='report':report(out,c)
            else:publish(out,c)
        except BaseException as e:
            status(out,a.action,'failed',error=type(e).__name__+': '+str(e));raise
