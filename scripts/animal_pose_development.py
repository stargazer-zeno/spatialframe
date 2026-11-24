"""Collect and verify answer-free animal landmark observations for 556 public development items.

Usage: animal_pose_development.py RUN prepare|collect|audit. Only public inputs,
an allow-listed source projection, and existing real localization/audit receipts enter
this pipeline. A frozen landmark worker receives only image pixels and a fixed prompt.
No answering model, task gold or predicted answer is loaded.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import subprocess

import animal_blind_pose as pilot
from mirrorframe.annotation_transport import transport_image
from mirrorframe.io import read_jsonl, sha256
from mirrorframe import pipeline_full as core

DATA=Path('data/annotations/native_official_v3')
HISTORY=Path('artifacts/runs/unified_sft_20261124T022451Z_pengxingchen-91/diagnostic')
PUBLIC=DATA/'val_inputs.jsonl'
TRAIN_SOURCES=Path('data/annotations/native_final_review_v2/sources.jsonl')
FROZEN_TRAIN=Path('reports/animal_blind_replication_v1/predictions_freeze.json')
PILOT=Path('reports/animal_blind_pose_v1/protocol.json')
read=pilot.read
FIELDS={'id','image','question','options'}
PACKET=FIELDS|{'category','image_sha256','route','part'}


def validation_metadata():
    # Filter the source catalogue before decoding any record. Validation rows contain
    # only these four public properties; this entry point never opens a score file.
    data=subprocess.run(['rg','--no-filename','"split": "val"',str(DATA/'sources.jsonl')],
                        check=True,stdout=subprocess.PIPE).stdout
    out={}
    for line in data.splitlines():
        row=json.loads(line)
        if set(row)!={'id','split','source_group','image_sha256'} or row['split']!='val' or row['id'] in out:
            raise ValueError('unexpected public validation source projection')
        out[row['id']]={k:row[k] for k in ('id','source_group','image_sha256')}
    if len(out)!=556:
        raise ValueError('validation metadata denominator')
    return out


def history_box(row,source_hash,config,run):
    files={}
    def bound(path):
        files[str(path.resolve())]=sha256(path);return read(path)
    key=row['id'];item=HISTORY/'items'/key;outer=bound(HISTORY/'results'/(key+'.json'))
    obs=outer['observation'];item_record=bound(item/'tool.json')
    if outer['id']!=key or item_record!=obs or obs['id']!=key or obs.get('geometry_origin')!='api_pixel_estimate':
        raise ValueError('target_method_identity')
    if sha256(row['image'])!=source_hash or obs['evidence_verified'] is not False:
        raise ValueError('source_identity')
    if obs['status']=='unavailable':
        return None,obs.get('failure','historical_tool_unavailable'),files
    if obs['status']!='ok' or sha256(obs['image'])!=obs['proposed_image_sha256']:
        raise ValueError('render_identity')
    rendered=Path(obs['image']);files[str(rendered.resolve())]=sha256(rendered)
    geo=bound(item/'pixel_geometry.json');audit=bound(item/'pixel_audit.json');norm=bound(item/'normalized_geometry.json')
    orig,w,h=transport_image(row['image'],run/'transport');marked,_,_=transport_image(rendered,run/'transport')
    prompt=core.TOOL_PROMPT.replace('Coordinates normalized 0..1000.',f'Coordinates are PIXELS of the supplied {w} by {h} image, NOT normalized.')
    prompt+=f'\nAlso output coordinate_space="pixel", image_size=[{w},{h}]. Origin [0,0] is top-left; bottom-right is [{w},{h}]. Every x must be in [0,{w}], every y in [0,{h}]. Use [xmin,ymin,xmax,ymax] boxes. Locate the whole animal owner, not just its head. Return only JSON.'
    for result,message,images in [(geo,prompt,[orig]),(audit,core.AUDIT_PROMPT,[orig,marked])]:
        expected=core.digest(dict(text=row['question'],prompt=message,images=[sha256(x) for x in images],
                                 model=config['VLM_MODEL'],base_url=config['VLM_BASE_URL']))
        if result['status']!='ok' or expected!=result['binding']:
            raise ValueError('target_request_or_render_audit_binding')
    verdict=audit['value']
    if verdict.get('verdict')!='pass' or not all(verdict.get(k) is True for k in ('owner_ok','target_ok','anchors_ok')):
        raise ValueError('historical_audit')
    g=geo['value'];v=norm['value']
    if norm['source_sha256']!=files[str((item/'pixel_geometry.json').resolve())] or g['coordinate_space']!='pixel' or g['image_size']!=[w,h] or g['status']!='ok':
        raise ValueError('historical_geometry_scaling')
    if g['target_visibility']!='visible' or v['target_visibility']!='visible':
        return None,'target_not_visible',files
    box=v['target_box'];expected=[x*1000/(h if i%2 else w) for i,x in enumerate(g['target_box'])]
    if len(box)!=len(expected) or len(box)!=4 or not all(math.isclose(x,y,abs_tol=1e-7,rel_tol=0) for x,y in zip(box,expected)) or not (0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000):
        raise ValueError('normalized_target')
    return box,'visible_target',files


def binding():
    paths=(PUBLIC,HISTORY/'protocol.json',HISTORY/'packet.jsonl',TRAIN_SOURCES,FROZEN_TRAIN,PILOT,
           Path(__file__),Path(pilot.__file__),Path(core.__file__))
    return {str(p.resolve()):sha256(p) for p in paths}


def eligible(row):
    return row['category']=='animal' and len(row['options'])==4 and {pilot.option_identity(o) for o in row['options']}==set(pilot.PAWS)


def prepare(run):
    cfg=pilot.checked_config();train_proto=read(PILOT);old=read(HISTORY/'protocol.json')
    if (cfg['VLM_MODEL'],cfg['VLM_BASE_URL'],pilot.PROMPT,pilot.TEXT)!=(train_proto['model'],train_proto['base_url'],train_proto['prompt'],train_proto['text']):
        raise ValueError('landmark model or prompt changed')
    if old['model']!=cfg['VLM_MODEL'] or old['base_url']!=cfg['VLM_BASE_URL'] or sha256(HISTORY/'packet.jsonl')!=old['dev']:
        raise ValueError('historical dev tool identity')
    public=read_jsonl(PUBLIC);site=validation_metadata();oldrows=read_jsonl(HISTORY/'packet.jsonl')
    if any(set(r)!=FIELDS for r in public) or any(set(r)!=PACKET for r in oldrows):
        raise ValueError('forbidden input fields')
    by={r['id']:r for r in oldrows}
    ids={r['id'] for r in public}
    if len(public)!=556 or len(ids)!=556 or len(oldrows)!=556 or ids!=set(by) or ids!=set(site):
        raise ValueError('incomplete public input')
    tr=read_jsonl(TRAIN_SOURCES)
    for key in ('id','source_group','image_sha256'):
        if {r[key] for r in tr}&{r[key] for r in site.values()}:
            raise ValueError('train/development source overlap')
    out=[]
    for r in public:
        key=r['id'];q=by[key];src=site[key]
        if any(r[k]!=q[k] for k in FIELDS) or src['image_sha256']!=q['image_sha256'] or sha256(r['image'])!=src['image_sha256']:
            raise ValueError('public image or question mismatch')
        request=eligible(q);box=None;files={};reason='inapplicable_public_options'
        if request:
            try:
                box,reason,files=history_box(r,src['image_sha256'],cfg,run)
            except (KeyError,ValueError,OSError,TypeError) as exc:
                reason='historical_binding_failed:'+type(exc).__name__+': '+str(exc)
        tx=transport_image(r['image'],run/'transport')[0] if box is not None else None
        out.append(dict(id=key,image=r['image'],image_sha256=src['image_sha256'],source_group=src['source_group'],
          question_sha256=core.digest(r['question']),options=r['options'],target_request=request,box=box,target_status=reason,
          tool_files=files,transport=tx,transport_sha256=sha256(tx) if tx else None))
    pilot.immutable(run/'queue.json',out)
    pilot.immutable(run/'protocol.json',dict(rows=len(out),sources=len({r['source_group'] for r in out}),animal4=sum(r['target_request'] for r in out),
        eligible=sum(r['box'] is not None for r in out),train_release_sources=len(tr),train_overlap_counts=[0,0,0],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),bindings=binding(),
        source_projection_sha256=core.digest(site),queue=sha256(run/'queue.json'),registered_plan='d05981e3',
        model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],prompt=pilot.PROMPT,text=pilot.TEXT,
        per_item_attempt_limit=3,max_concurrency=4,source='public_original_validation',evidence_verified=False))
    print('FROZEN_QUEUE',len(out),sum(r['target_request'] for r in out),Counter(r['target_status'] for r in out),flush=True)


def ground(row,cfg,api):
    image=row['transport']
    if sha256(image)!=row['transport_sha256']:
        raise ValueError('actual upload bytes changed')
    key=row['image_sha256']
    response=api.call(key,'blind_pose',{'image':image},pilot.PROMPT,images=[image],text=pilot.TEXT)
    exp=core.digest(dict(text=pilot.TEXT,prompt=pilot.PROMPT,images=[row['transport_sha256']],model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL']))
    if response['binding']!=exp:
        raise ValueError('request identity')
    status='technical_error';points={}
    if response['status']=='ok':
        try:
            points=pilot.pose_points(response['value']);status='ok' if points else 'no_visible_named_landmarks'
        except ValueError:
            status='invalid_pose_schema'
    return dict(points=points,status=status,receipt=sha256(api.run/'items'/key/'blind_pose.json'))


def feature(row,obs=None):
    choice=None;points={};receipt=None
    if obs is None:
        if row['box'] is not None:
            raise ValueError('missing eligible blind observation')
        status='not_requested_no_eligible_target'
    else:
        points=obs['points'];receipt=obs['receipt'];status=obs['status']
        if status=='ok':
            choice,_=pilot.match(points,row['box'],row['options'])
    return dict(id=row['id'],stage='development556',source_group=row['source_group'],image_sha256=row['image_sha256'],
        question_sha256=row['question_sha256'],target_box=row['box'],target_status=row['target_status'],pose_status=status,
        paw_centers=points,unique_match_option=choice,matched_anatomy=pilot.option_identity(row['options'][choice]) if choice is not None else None,
        pose_receipt_sha256=receipt,target_record_hashes=row['tool_files'],target_request=row['target_request'],pose_request=row['box'] is not None,
        evidence_verified=False)


def collect(run):
    proto=read(run/'protocol.json')
    if binding()!=proto['bindings'] or sha256(run/'queue.json')!=proto['queue']:
        raise ValueError('public observation protocol changed')
    rows=read(run/'queue.json');unique={}
    for r in rows:
        if r['box'] is None:continue
        h=r['image_sha256']
        if h in unique and unique[h]['transport_sha256']!=r['transport_sha256']:
            raise ValueError('conflicting input hashes')
        unique[h]=r
    cfg=pilot.checked_config();api=core.Api(cfg,run);obs={}
    jobs=iter(unique.values())
    def status():
        core.atom(run/'status.json',dict(stage='collect',status='running',unique_completed=len(obs),unique_total=len(unique),utc=pilot.timestamp()))
    status()
    with ThreadPoolExecutor(max_workers=4) as pool:
        active={}
        def send():
            row=next(jobs,None)
            if row is not None:active[pool.submit(ground,row,cfg,api)]=row['image_sha256']
        for _ in range(4):send()
        while active:
            item=next(as_completed(active));key=active.pop(item);value=item.result();obs[key]=value
            if len(obs)%10==0:
                status();print('observations',len(obs),flush=True)
            if not api.stop.is_set():send()
    if len(obs)!=len(unique):
        raise RuntimeError('provider circuit open, original receipts retained')
    records=[feature(r,obs[r['image_sha256']] if r['box'] is not None else None) for r in rows]
    pilot.immutable(run/'public_evidence.json',records)
    path=run/'public_evidence_freeze.json'
    if not path.exists():
        core.atom(path,dict(evidence_sha256=sha256(run/'public_evidence.json'),protocol_sha256=sha256(run/'protocol.json'),
          rows=556,eligible=proto['eligible'],animal4=proto['animal4'],utc=pilot.timestamp()))
    print('FROZEN_OBSERVATIONS',sha256(run/'public_evidence.json'),flush=True)


def audit(run):
    r=read(run/'public_evidence_freeze.json');p=read(run/'protocol.json')
    if r['evidence_sha256']!=sha256(run/'public_evidence.json') or r['protocol_sha256']!=sha256(run/'protocol.json') or p['bindings']!=binding():
        raise ValueError('frozen files differ')
    if sha256(run/'queue.json')!=p['queue'] or core.digest(validation_metadata())!=p['source_projection_sha256']:
        raise ValueError('public queue binding')
    rows=read(run/'queue.json');evidence=read(run/'public_evidence.json');assert len(rows)==len(evidence)==556
    unique=set();attempts=[];poses=Counter();names=Counter();sources=set()
    for row,e in zip(rows,evidence):
        assert (e['id'],e['source_group'],e['image_sha256'],e['question_sha256'])==(row['id'],row['source_group'],row['image_sha256'],row['question_sha256'])
        assert e['target_request']==row['target_request'] and e['pose_request']==(row['box'] is not None)
        assert e['evidence_verified'] is False and not set(e)&{'gold','answer','logits','parent','direct','prediction','score'}
        assert all(sha256(path)==h for path,h in e['target_record_hashes'].items())
        points={};expected=None;k=row['image_sha256'];sources.add(row['source_group'])
        if row['box'] is not None:
            base=run/'items'/k;rec=read(base/'blind_pose.json')
            assert e['pose_receipt_sha256']==sha256(base/'blind_pose.json')
            assert sha256(row['transport'])==row['transport_sha256']
            exp=core.digest(dict(text=p['text'],prompt=p['prompt'],images=[row['transport_sha256']],model=p['model'],base_url=p['base_url']))
            assert rec['binding']==exp
            if k not in unique:
                unique.add(k);aa=[read(f) for f in (base/'blind_pose_attempts').glob('*.json')]
                assert 1<=len(aa)<=3 and all(x['binding']==exp for x in aa)
                attempts.extend(aa)
            if rec['status']=='ok':
                raw=rec['raw']['choices'][0]['message']['content'].strip()
                if raw.startswith('```'):raw=raw.split('\n',1)[1].rsplit('```',1)[0]
                val=json.loads(raw);assert val==rec['value']
                if e['pose_status']!='invalid_pose_schema':
                    points={n:v for n,v in val.items() if n in pilot.PAWS and v is not None}
                    assert points==e['paw_centers']
            x1,y1,x2,y2=row['box'];hits=[n for n,(x,y) in points.items() if x1<=x<=x2 and y1<=y<=y2]
            if len(hits)==1:expected=hits[0]
        else:
            assert e['pose_receipt_sha256'] is None and e['paw_centers']=={} and e['matched_anatomy'] is None
        assert e['matched_anatomy']==expected
        if expected is not None:
            assert pilot.option_identity(row['options'][e['unique_match_option']])==expected
            names[expected]+=1
        else:assert e['unique_match_option'] is None
        poses[e['pose_status']]+=1
    expected_paths={f.parent.name for f in (run/'items').glob('*/blind_pose.json')}
    assert expected_paths==unique and len(sources)==p['sources']
    usage=Counter()
    for a in attempts:usage.update({k:v for k,v in a.get('raw',{}).get('usage',{}).items() if isinstance(v,int)})
    summary=dict(rows=len(rows),source_groups=len(sources),animal4=p['animal4'],logical_target_requests=sum(e['target_request'] for e in evidence),
      logical_pose_requests=sum(e['pose_request'] for e in evidence),new_physical_target_requests=0,new_physical_pose_images=len(unique),
      physical_pose_attempts=len(attempts),http_statuses=dict(Counter(str(a.get('http_status')) for a in attempts)),
      request_component_seconds=sum(a.get('seconds',0) for a in attempts),usage=dict(usage),pose_status=dict(poses),
      target_status=dict(Counter(e['target_status'] for e in evidence)),matches=sum(names.values()),semantic_matches=dict(names),
      evidence_sha256=r['evidence_sha256'],has_answer_labels=False,has_model_scores=False,evidence_verified=False)
    pilot.immutable(run/'public_audit.json',summary)
    core.atom(run/'status.json',dict(stage='audited',status='complete',utc=pilot.timestamp(),evidence_sha256=r['evidence_sha256'],rows=len(rows)))
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('stage',choices=['prepare','collect','audit'])
    args=parser.parse_args();run=args.run.resolve()
    with core.exclusive(run):
        try:
            {'prepare':prepare,'collect':collect,'audit':audit}[args.stage](run)
        except Exception as exc:
            core.atom(run/'status.json',dict(stage=args.stage,status='failed',error=type(exc).__name__+': '+str(exc),utc=pilot.timestamp()))
            raise
