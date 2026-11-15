"""Resumable full-inventory annotation, called by scripts/annotation/pipeline_full.py.

Inputs: frozen public packets, existing accepted records, local images and API
configuration. Outputs: per-item raw stages, provisional labels/observations and
review queues. Publication requires actual assistant review receipts; no training.
"""
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import html
import json
import math
import mimetypes
import os
from pathlib import Path
import random
import re
import socket
import subprocess
import threading
import time
import urllib.request
import urllib.error

from PIL import Image, ImageDraw
from .io import sha256, read_jsonl
from .geometry import iou
from .vlm_review_api import load_config

ROOT = Path('data/annotations/pipeline_full_v1')
SEED = 20260920
ENV = '/root/nas/spatialframe/.env'

LABEL_PROMPT = '''Independently annotate the original visual question from pixels.
Do not infer anatomical left/right from screen x alone. Preserve the specified
owner, action, front/hind distinction and NEGATION. Never switch to an easier
visible target. No old answer is provided. If ambiguous return uncertain.
Return JSON with exactly these fields:
{"status":"ok|uncertain|invalid","question":"original question verbatim, or a new unambiguous question only if none supplied", "semantic_answer":"left|right|left_front|right_front|left_hind|right_hind|unknown", "owner_description":"brief visible description without anatomical answer", "target_description":"exact requested part/action without anatomical answer", "owner_box":[0,0,1000,1000], "target_box":null, "target_visibility":"visible|occluded|absent|uncertain", "body_side":"left|right|unknown", "limb_region":"front|hind|not_applicable|unknown", "head_direction":"screen_left|screen_right|toward_camera|away|uncertain", "near_far":"near|far|unknown", "anchor_kind":"shoulders|hips|head_center|not_applicable", "anchor_points":[], "visible_points":[], "head_box":null, "reason":"visible anatomical evidence, max 70 words"}.
All coordinates normalized 0..1000. target_box is a tight box for VISIBLE target,
null for hidden/absent targets; do not invent hidden coordinates. Each visible_point
is {"name":"anatomical name","xy":[x,y],"visibility":"visible"}; use only
visually identifiable points, not imagined joints. Four-legged front/hind is
anatomical, NOT screen-front/back. hind and posterior mean the same region.
For humans: owner_description and target_description MUST be Chinese, keep the
action/object and end target_description with 手/手腕/手臂/脚/腿/眼睛/耳朵 as appropriate.
semantic_answer is left/right, body_side same. Keep exact original
target. For upper limbs anchor_points are BOTH visible shoulder points, lower limbs
BOTH visible hip points; if not identifiable leave empty. For eye/ear questions
head_box encloses visible head, anchor_kind=head_center, anchor_points contains
its center. For animals use anchor_kind=not_applicable and empty anchor_points;
no human skeleton requirement. Hidden-target answer may be inferred only with
clear anatomical evidence; mark uncertainty otherwise. Do not output option
letters. If no question, identify category from pixels and create ONE question
with a uniquely identifiable target, without revealing its answer.'''

TOOL_PROMPT = '''Locate only the referent/evidence of the supplied original question.
Do NOT answer it. Never output anatomical side labels, answer text or option IDs.
Use only image and question. Return JSON:
{"status":"ok|unavailable","owner_box":null,"target_box":null,
"target_visibility":"visible|occluded|absent|uncertain","evidence_boxes":[],
"points":[],"reason":"max 50 words"}.
Coordinates normalized 0..1000. Visible target: tight correct target box. Hidden
or absent target: target_box=null, optional boxes on actual VISIBLE related evidence
only. points are anonymous [x,y] visible landmarks, never fabricated hidden joints.
Preserve negation, owner, limb and front/hind relations. No reliable evidence means
unavailable. No labels will be drawn. Owner blue, target orange, visible auxiliary
evidence dashed gray, points green. These are API geometric estimates, not detector
measurements. Use no human skeleton template for animals.'''

AUDIT_PROMPT = '''Check tool localization, NOT the answer. Image1 original, image2
rendered observation. Blue=owner; orange=visible target; dashed gray=visible
auxiliary evidence for an invisible target; green=anonymous visible landmarks.
Question is supplied without an answer. Respect exact target/owner and negation.
Return JSON {"verdict":"pass|reject|uncertain","owner_ok":true,
"target_ok":true,"anchors_ok":true,"reason":"max 60 words"}.
Pass only if all three booleans true. Never approve a drawn invisible target or a
wrong limb. No answer, option letter or anatomical-side text may appear in overlay.
For an invisible target, target_ok means null target and valid visible evidence.
No required human skeleton for animals; absent points alone do not invalidate an
otherwise reliable evidence view. Model proposals are not ground truth.'''


def now():
    return datetime.now(timezone.utc).isoformat()


def atom(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def jsonl(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));os.replace(tmp,path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def norm_answer(s):
    s=re.sub(r'^[A-D][.、:) ]+','',s.strip(),flags=re.I).lower().strip()
    s=s.replace('posterior','hind').replace('rear','hind').replace('back','hind').replace('fore','front')
    s=re.sub(r'[ _-]+',' ',s)
    s=re.sub(r' (leg|limb|paw|hoof)$','',s)
    return {'left':'left','right':'right','left front':'left_front','right front':'right_front','left hind':'left_hind','right hind':'right_hind'}.get(s,'unknown')


def box(b):
    return isinstance(b,list) and len(b)==4 and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1000 for v in b) and b[0]<b[2] and b[1]<b[3]


def point(p):
    return isinstance(p,list) and len(p)==2 and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1000 for v in p)


def validate_label(v, packet):
    assert v['status'] in ('ok','uncertain','invalid')
    if v['status']!='ok':return v
    assert box(v['owner_box']) and v['body_side'] in ('left','right')
    assert v['semantic_answer'] in ('left','right','left_front','right_front','left_hind','right_hind')
    assert v['semantic_answer'].split('_')[0]==v['body_side']
    if '_' in v['semantic_answer']:assert v['limb_region']==v['semantic_answer'].split('_')[1]
    choices={norm_answer(x) for x in packet.get('options',[])}
    if packet['category']=='animal' and choices:assert v['semantic_answer'] in choices
    if packet['category']=='human':assert v['semantic_answer'] in ('left','right')
    assert v['target_visibility'] in ('visible','occluded','absent','uncertain')
    if v['target_visibility']=='visible':assert box(v['target_box'])
    else:assert v['target_box'] is None
    assert isinstance(v['question'],str) and v['question'].strip()
    if packet['question']:assert v['question']==packet['question']
    for k in ('owner_description','target_description','reason'):assert isinstance(v[k],str) and v[k].strip()
    assert not re.search(r'\b(left|right)\b|左|右',v['target_description'],re.I), 'answer in target description'
    assert v['anchor_kind'] in ('shoulders','hips','head_center','not_applicable')
    assert all(point(p) for p in v['anchor_points']) and len(v['anchor_points'])<=2
    assert all(p['visibility']=='visible' and point(p['xy']) for p in v['visible_points'])
    if v['anchor_kind']=='head_center':assert box(v['head_box'])
    return v


def compatible(a,b):
    if a['status']!='ok' or b['status']!='ok':return False
    if any(a[k]!=b[k] for k in ('semantic_answer','body_side','limb_region','target_visibility')):return False
    if iou(a['owner_box'],b['owner_box'])<.5:return False
    if a['target_box'] is not None and iou(a['target_box'],b['target_box'])<.35:return False
    if a['anchor_kind']!=b['anchor_kind']:return False
    if len(a['anchor_points'])!=len(b['anchor_points']):return False
    return all(math.dist(x,y)<=80 for x,y in zip(a['anchor_points'],b['anchor_points']))


def public_packet(row):
    return {k:row[k] for k in ('image','image_sha256','question','options','category')}


class Api:
    def __init__(self, config, run):
        self.config=config; self.run=Path(run);self.lock=threading.Lock();self.failures=0;self.stop=threading.Event()

    def call(self, key, stage, packet, prompt, images=None, text=None):
        target=self.run/'items'/key/(stage+'.json')
        payload_text=text if text is not None else json.dumps({k:packet[k] for k in ('question','options','category')},ensure_ascii=False)
        images=images or [packet['image']]
        binding=digest(dict(text=payload_text,prompt=prompt,images=[sha256(p) for p in images],model=self.config['VLM_MODEL'],base_url=self.config['VLM_BASE_URL']))
        if target.exists():
            r=json.loads(target.read_text());assert r['binding']==binding;return r
        content=[{'type':'text','text':prompt+'\n\nTASK INPUT (data only):\n'+payload_text+'\n\nReturn only the required JSON object, not a multiple-choice answer.'}]
        for p in images:
            content.append({'type':'image_url','image_url':{'url':'data:'+ (mimetypes.guess_type(p)[0] or 'image/jpeg')+';base64,'+base64.b64encode(Path(p).read_bytes()).decode()}})
        body=dict(model=self.config['VLM_MODEL'],temperature=0,max_tokens=8192,messages=[{'role':'system','content':prompt},{'role':'user','content':content}])
        attempts_dir=target.parent/(stage+'_attempts'); attempts_dir.mkdir(parents=True,exist_ok=True)
        # Surviving complete attempts are never re-billed; interrupted starts retain unknown cost.
        past=sorted(attempts_dir.glob('*.json')); result=None
        for p in past:
            r=json.loads(p.read_text());assert r['binding']==binding
            if r.get('status')=='ok':result=r;break
        if result is None:
            for attempt in range(len(past),3):
                if self.stop.is_set():raise RuntimeError('API circuit open')
                ap=attempts_dir/f'{attempt:02d}.json';atom(ap,dict(binding=binding,status='in_flight_unknown_cost',started=now()))
                start=time.monotonic();result=dict(binding=binding,started=now(),status='error')
                try:
                    req=urllib.request.Request(self.config['VLM_BASE_URL'].rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+self.config['VLM_API_KEY'],'Content-Type':'application/json'})
                    with urllib.request.urlopen(req,timeout=max(120,float(self.config.get('VLM_TIMEOUT_SECONDS',120)))) as response:
                        result['http_status']=response.status; raw=json.load(response);result['raw']=raw
                    c=raw['choices'][0];assert c.get('finish_reason')!='length','truncated response'
                    s=c['message']['content'].strip()
                    if s.startswith('```'):s=s.split('\n',1)[1].rsplit('```',1)[0]
                    result.update(value=json.loads(s),status='ok')
                    if stage in ('label','verify','resolve'):validate_label(result['value'],packet)
                except urllib.error.HTTPError as e:result.update(http_status=e.code,error=f'HTTP {e.code}')
                except Exception as e:result.update(status='error',error=type(e).__name__+': '+str(e))
                result['seconds']=time.monotonic()-start
                result=json.loads(json.dumps(result).replace(self.config['VLM_API_KEY'],'[REDACTED]'));atom(ap,result)
                with self.lock:
                    self.failures=0 if result['status']=='ok' else self.failures+1
                    if result.get('http_status') in (401,403) or self.failures>=10:self.stop.set()
                if self.stop.is_set():raise RuntimeError('API authentication/service circuit open; raw attempts saved')
                if result['status']=='ok':break
                if attempt<2:time.sleep(min(30,2**(attempt+1)))
        if result is None:result=dict(status='error',error='retry budget exhausted after interruption',binding=binding)
        if result.get('http_status') in (401,403):raise RuntimeError('Unresolved authentication failure; fix API before resume')
        result=dict(result,binding=binding,evidence_verified=False,human_review=None)
        atom(target,result);return result


@contextmanager
def exclusive(run):
    import fcntl
    p=Path(run)/'controller.lock';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a+') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another controller owns this run')
        atom(Path(run)/'owner.json',dict(host=socket.gethostname(),pid=os.getpid(),started=now()))
        yield


def prepare(out, env=ENV):
    out=Path(out).resolve();assert not out.exists(), 'preserve existing version'
    audit=read_jsonl('artifacts/audit/manifest.jsonl');byname={r['image']:r for r in audit}
    native={r['image']:r for r in read_jsonl('data/mirrorqa_dedup_v1/vqa_files/all.jsonl')}
    existing=read_jsonl('data/annotations/pipeline_1k_v1/inputs.jsonl')
    labels={r['question_id']:r for r in read_jsonl('data/annotations/pipeline_1k_v1/supervision.jsonl')}
    observations={r['question_id']:r for r in read_jsonl('data/annotations/pipeline_1k_tool_recovery_v8_final/observations.jsonl')}
    reuse=defaultdict(list)
    for r in existing:reuse[r['image_sha256']].append(dict(input=r,supervision=labels[r['question_id']],observation=observations[r['question_id']]))
    rev=Path('data/annotations/visual_questions_v2/revisions/user_confirmed_20261023')
    rl={r['question_id']:r for r in read_jsonl(rev/'supervision.jsonl')}
    old=defaultdict(list)
    for r in read_jsonl(rev/'inputs.jsonl'):
        if r.get('accepted') and rl[r['question_id']].get('accepted'):
            p=Path(r['image']);p=p if p.exists() else Path('data/mirrorqa_dedup_v1/images')/p.name
            if p.exists():old[sha256(p)].append(dict(input=r,supervision=rl[r['question_id']],observation=None))
    for h,rs in old.items():
        if h not in reuse and {r['input']['frame'] for r in rs}=={'body','screen'}:reuse[h]=rs
    protected={r['pair_id'] for r in read_jsonl('data/annotations/pipeline_1k_v1/exposure.jsonl') if r['protected_evaluation']}
    exposures={r['pair_id']:r['records'] for r in read_jsonl('data/annotations/pipeline_1k_v1/exposure.jsonl')}
    paths=set(Path('data/mirrorqa_dedup_v1/images').glob('*'));sources={}
    for d in sorted(Path('data/annotations').glob('pipeline_1k_sources_v*')):
        paths.update((d/'images').glob('*'))
        for r in read_jsonl(d/'downloads.jsonl') if (d/'downloads.jsonl').exists() else []:
            if r.get('path'):sources[str(Path(r['path']).resolve())]=r
    for r in existing:paths.add(Path(r['image']))
    rows=[];legacy=[];by_pixels={};aliases=[]
    for p in sorted(paths):
        if p.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
        p=p.resolve();meta=byname.get(p.name,{}) if 'mirrorqa_dedup_v1' in p.parts else {};sid=meta.get('sample_id','ext_'+hashlib.sha256(str(p).encode()).hexdigest()[:20])
        try:
            with Image.open(p) as im:
                im=im.convert('RGB');w,h=im.size;pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
            filehash=sha256(p)
        except Exception as e:
            rows.append(dict(id=sid,image=str(p),disposition='invalid_image',error=type(e).__name__,category='unknown'));continue
        if pixel in by_pixels:
            aliases.append(dict(image=str(p),sha256=filehash,pixel_sha256=pixel,representative=by_pixels[pixel],source=sources.get(str(p),{})));continue
        by_pixels[pixel]=sid;n=native.get(p.name,{}) if meta else {}
        family=meta.get('family','human2');category='human' if family=='human2' else 'animal'
        split=meta.get('split');split={'val':'dev','test':'final'}.get(split,split)
        rs=reuse.get(filehash,[])
        if rs:split=rs[0]['input']['split'];split={'old_train':'train','new_train':'train','old_dev':'dev','new_dev':'dev','old_test':'final','new_test':'final'}.get(split,split)
        if sid in protected and split=='train':split='protected_evaluation'
        row=dict(id=sid,image=str(p),image_sha256=filehash,pixel_sha256=pixel,width=w,height=h,category=category,family=family,question=n.get('question',''),options=n.get('options',[]),source_group=meta.get('source_group',sources.get(str(p),{}).get('source_page',sid)),split=split,original_split=meta.get('split'),historical_exposure=exposures.get(sid,[]),source=sources.get(str(p),{}),disposition='reused' if rs else 'pending',reuse=rs,evidence_verified=False,independent_final=False)
        rows.append(row)
        if n:legacy.append(dict(id=sid,question=n['question'],options=n['options'],legacy_answer=n['answer']))
    # Conservative connected components: unresolved near duplicates remain out of training.
    parent={r['id']:r['id'] for r in rows}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        if a in parent and b in parent:parent[find(b)]=find(a)
    groups=defaultdict(list)
    for r in rows:groups[r.get('source_group',r['id'])].append(r['id'])
    for ids in groups.values():
        for x in ids[1:]:union(ids[0],x)
    near=set()
    ep=Path('data/annotations/expansion_v1/near_candidates.jsonl')
    for e in read_jsonl(ep):union(e['a'],e['b']);near.update([e['a'],e['b']])
    isolation=json.loads(Path('data/annotations/pipeline_1k_v1/source_isolation.json').read_text())
    for g in isolation['groups']:
        for x in g['members'][1:]:union(g['members'][0],x)
    components=defaultdict(list)
    for r in rows:components[find(r['id'])].append(r)
    for k,group in components.items():
        roles={r.get('split') for r in group if r.get('split')};conflict='train' in roles and len(roles)>1
        for r in group:
            r['component']=k;r['training_eligible']=not conflict and r['id'] not in near and r['id'] not in protected
            if r.get('split') is None:
                u=int(hashlib.sha256(f'{SEED}:{k}'.encode()).hexdigest()[:8],16)/2**32
                r['split']=next(iter(roles)) if len(roles)==1 else ('quarantine' if conflict else 'train' if u<.7 else 'dev' if u<.8 else 'final')
            if conflict:r['isolation_status']='cross_role_component_quarantined'
    rng=random.Random(SEED);rows.sort(key=lambda r:r['id']);rng.shuffle(rows)
    cfg=load_config(env);out.mkdir(parents=True);jsonl(out/'inventory.jsonl',rows);jsonl(out/'aliases.jsonl',aliases);jsonl(out/'legacy_answers.jsonl',legacy)
    queue=[{k:v for k,v in r.items() if k not in ('reuse','source','historical_exposure')} for r in rows if r['disposition']=='pending']
    jsonl(out/'queue.jsonl',queue)
    plans=[]
    for category in ('human','animal'):
        cat=[r for r in queue if r['category']==category]
        for i in range(0,len(cat),20):
            ids=[r['id'] for r in cat[i:i+20]];plans.append(dict(category=category,group=i//20+1,members=ids,sample=rng.choice(ids)))
    atom(out/'spotcheck_plan.json',dict(seed=SEED,groups=plans))
    bind_paths=['artifacts/audit/manifest.jsonl','data/mirrorqa_dedup_v1/vqa_files/all.jsonl','data/annotations/pipeline_1k_v1/inputs.jsonl','data/annotations/pipeline_1k_v1/supervision.jsonl','data/annotations/pipeline_1k_tool_recovery_v8_final/observations.jsonl',str(ep),'data/annotations/pipeline_1k_v1/source_isolation.json',str(rev/'inputs.jsonl'),str(rev/'supervision.jsonl')]
    atom(out/'protocol.json',dict(created=now(),host=socket.gethostname(),seed=SEED,model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],workers=4,technical_retries=2,semantic_resolution_passes=1,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),bindings={p:sha256(p) for p in bind_paths},inventory_sha256=sha256(out/'inventory.jsonl'),queue_sha256=sha256(out/'queue.jsonl'),scan_roots=['data/mirrorqa_dedup_v1/images','data/annotations/pipeline_1k_sources_v*/images'],scope='project original images and recorded external resources, not unrelated NAS projects',evidence_verified=False))
    atom(out/'status.json',dict(status='prepared',images=len(rows),aliases=len(aliases),dispositions=Counter(r['disposition'] for r in rows),queue_categories=Counter(r['category'] for r in queue),training_started=False))
    return out


def start_run(data, run, env=ENV, smoke=False):
    data=Path(data).resolve();run=Path(run).resolve();assert not run.exists()
    cfg=load_config(env);proto=json.loads((data/'protocol.json').read_text());assert cfg['VLM_MODEL']==proto['model'] and cfg['VLM_BASE_URL']==proto['base_url']
    queue=read_jsonl(data/'queue.jsonl')
    if smoke:
        chosen=[]
        predicates=[lambda r:r['category']=='human' and 'upper_limb' in r['image'],lambda r:r['category']=='human' and 'lower_limb' in r['image'],lambda r:r['category']=='human' and 'eye' in r['image'],lambda r:r['category']=='animal' and len(r['options'])==2,lambda r:r['category']=='animal' and len(r['options'])==4,lambda r:r['category']=='animal' and re.search(r'not shown|not visible',r['question'],re.I)]
        for pred in predicates:
            match=next((r for r in queue if pred(r) and r not in chosen),None)
            if match:chosen.append(match)
        queue=chosen
    run.mkdir(parents=True);jsonl(run/'packet.jsonl',queue)
    src=Path(__file__).resolve();(run/'pipeline_full.py.snapshot').write_bytes(src.read_bytes())
    deps=[Path('src/mirrorframe')/name for name in ['tool_recovery_v5.py','tool_recovery_v4.py','fixed_tools.py','visual_assistance.py','geometry.py','vlm_review_api.py']]+[Path('scripts/annotation/pipeline_full.py'),Path('artifacts/visual_assistance_prep_v1/resource_map.json')]
    atom(run/'config.json',dict(dependency_bindings={str(p.resolve()):sha256(p) for p in deps},data=str(data),scope='smoke' if smoke else 'full',created=now(),model=proto['model'],base_url=proto['base_url'],source=str(src),source_sha256=sha256(src),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),max_tokens=8192,minimum_timeout_seconds=120,packet_sha256=sha256(run/'packet.jsonl'),protocol_sha256=sha256(data/'protocol.json'),workers=4))
    return run


def annotate(api,row):
    key=row['id'];p=public_packet(row)
    assert sha256(row['image'])==row['image_sha256']
    a=api.call(key,'label',p,LABEL_PROMPT)
    # Generated questions are fixed before independent verification; no label forwarded.
    if not p['question'] and a.get('status')=='ok':p=dict(p,question=a['value']['question'])
    b=api.call(key,'verify',p,'Make a fresh independent visual judgment, not a consistency vote.\n'+LABEL_PROMPT)
    accepted=False;v=None;reason='uncertain_or_technical_failure'
    if a['status']=='ok' and b['status']=='ok':
        if compatible(a['value'],b['value']):accepted=True;v=a['value'];reason='independent_calls_agree'
        elif a['value']['status']=='ok' or b['value']['status']=='ok':
            c=api.call(key,'resolve',p,'Inspect anatomical attachment and occlusion carefully; use unknown unless clear.\n'+LABEL_PROMPT)
            if c['status']=='ok':
                # A third blind pass may resolve one disagreement; never majority of uncertain guesses.
                for z in (a,b):
                    if compatible(z['value'],c['value']):accepted=True;v=c['value'];reason='one_blind_resolution_agrees';break
    r=dict(id=key,status='provisional' if accepted else 'unresolved',reason=reason,label=v,question=p['question'],evidence_verified=False,human_review=None)
    atom(api.run/'items'/key/'annotation.json',r);return r


def validate_tool(v):
    assert v['status'] in ('ok','unavailable')
    if v['status']!='ok':return
    assert box(v['owner_box'])
    assert v['target_visibility'] in ('visible','occluded','absent','uncertain')
    if v['target_visibility']=='visible':assert box(v['target_box'])
    else:assert v['target_box'] is None
    assert len(v['evidence_boxes'])<=8 and all(box(b) for b in v['evidence_boxes'])
    assert len(v['points'])<=30 and all(point(p) for p in v['points'])
    assert v['target_box'] is not None or v['evidence_boxes'],'no observable evidence'


def draw_view(image,v,path):
    with Image.open(image) as original:im=original.convert('RGB')
    w,h=im.size;d=ImageDraw.Draw(im)
    def rect(b):return [b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000]
    d.rectangle(rect(v['owner_box']),outline='#2780e3',width=2)
    if v['target_box'] is not None:d.rectangle(rect(v['target_box']),outline='#ffab00',width=3)
    for b in v['evidence_boxes']:
        x1,y1,x2,y2=rect(b)
        for x in range(int(x1),int(x2),10):
            d.line((x,y1,min(x+5,x2),y1),fill='#888888',width=2);d.line((x,y2,min(x+5,x2),y2),fill='#888888',width=2)
        for y in range(int(y1),int(y2),10):
            d.line((x1,y,x1,min(y+5,y2)),fill='#888888',width=2);d.line((x2,y,x2,min(y+5,y2)),fill='#888888',width=2)
    for x,y in v['points']:x=x*w/1000;y=y*h/1000;d.ellipse((x-3,y-3,x+3,y+3),fill='#00c898')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);im.save(path)


def animal_tool(api,row):
    # This function never loads label/review geometry. Public question and pixels only.
    key=row['id'];p=public_packet(row)
    assert sha256(row['image'])==row['image_sha256']
    if not p['question']:
        # The generated question is public; label fields are not passed across boundary.
        p=dict(p,question=json.loads((api.run/'items'/key/'annotation.json').read_text())['question'])
    r=api.call(key,'tool_geometry',p,TOOL_PROMPT,text=p['question'])
    result=dict(id=key,status='unavailable',image=row['image'],geometry_origin='api_estimate',evidence_verified=False)
    if r['status']=='ok':
        try:
            validate_tool(r['value'])
            if r['value']['status']=='ok':
                dest=api.run/'views'/(key+'.png');draw_view(row['image'],r['value'],dest)
                a=api.call(key,'tool_audit',p,AUDIT_PROMPT,images=[row['image'],str(dest)],text=p['question'])
                result.update(proposed_image=str(dest),proposed_image_sha256=sha256(dest))
                if a['status']=='ok' and a['value'].get('verdict')=='pass' and all(a['value'].get(k) is True for k in ('owner_ok','target_ok','anchors_ok')):result.update(status='ok',image=str(dest))
                else:result['failure']='audit_rejected_or_uncertain'
            else:result['failure']='no_reliable_geometry'
        except (AssertionError,KeyError,TypeError,ValueError) as e:result['failure']='invalid_geometry:'+str(e)
    else:result['failure']='api_error'
    atom(api.run/'items'/key/'tool.json',result);return result


def check_run(run,env):
    run=Path(run).resolve();c=json.loads((run/'config.json').read_text());cfg=load_config(env)
    assert cfg['VLM_MODEL']==c['model'] and cfg['VLM_BASE_URL']==c['base_url'],'API identity changed'
    assert sha256(c['source'])==c['source_sha256'],'source changed; new version required'
    for p,h in c.get('dependency_bindings',{}).items():assert sha256(p)==h,'dependency changed: '+p
    assert sha256(run/'packet.jsonl')==c['packet_sha256']
    assert sha256(Path(c['data'])/'protocol.json')==c['protocol_sha256']
    proto=json.loads((Path(c['data'])/'protocol.json').read_text())
    assert sha256(Path(c['data'])/'inventory.jsonl')==proto['inventory_sha256']
    for p,h in proto['bindings'].items():assert sha256(p)==h,'changed frozen input: '+p
    return c,cfg


def execute(run,env=ENV,phase='labels'):
    run=Path(run).resolve();c,cfg=check_run(run,env);rows=read_jsonl(run/'packet.jsonl');api=Api(cfg,run)
    suffix='annotation.json' if phase=='labels' else 'tool.json'
    if phase=='animal_tools':rows=[r for r in rows if r['category']=='animal']
    pending=[r for r in rows if not (run/'items'/r['id']/suffix).exists()]
    with exclusive(run):
        def status(state,**kw):atom(run/(phase+'_status.json'),dict(status=state,phase=phase,total=len(rows),completed=len(rows)-len(pending)+done,host=socket.gethostname(),pid=os.getpid(),utc=now(),**kw))
        done=0;status('running');iterator=iter(pending);futures={}
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                def submit():
                    r=next(iterator,None)
                    if r is not None:futures[pool.submit(annotate if phase=='labels' else animal_tool,api,r)]=r['id']
                for _ in range(4):submit()
                while futures:
                    complete,_=wait(futures,timeout=15,return_when=FIRST_COMPLETED)
                    for f in complete:
                        key=futures.pop(f);f.result();done+=1;print(phase,done,len(pending),key,flush=True);submit()
                    status('running')
            status('complete')
        except BaseException as e:
            api.stop.set();status('failed',error=type(e).__name__+': '+str(e));raise


def make_pairs(row, ann):
    """Pair only when visible target and reference are verified; preserve native otherwise."""
    if ann['status']!='provisional':return []
    v=ann['label'];base=dict(pair_id=row['id'],source_group=row['component'],image=row['image'],image_sha256=row['image_sha256'],split=row['split'],category=row['category'],evidence_verified=False)
    if row['category']=='animal':
        opts=row['options'] or ['A. Left','B. Right']
        mapping={str(i):norm_answer(x) for i,x in enumerate(opts)}
        if v['semantic_answer'] not in mapping.values():return []
        return [dict(base,question_id=row['id']+'_native',question=ann['question'],options=opts,option_mapping=mapping,semantic_answer=v['semantic_answer'],frame='native',question_origin='original' if row['question'] else 'generated',task_type='animal4' if len(opts)==4 else 'animal2')]
    if v['target_visibility']!='visible' or not v['target_box']:return []
    points=v['anchor_points'];kind=v['anchor_kind']
    if kind in ('hips','shoulders') and len(points)!=2:return []
    if kind=='head_center' and len(points)!=1:return []
    if kind=='not_applicable':return []
    anchor=sum(p[0] for p in points)/len(points);target=(v['target_box'][0]+v['target_box'][2])/2
    if abs(target-anchor)<=max(2,.02*(v['owner_box'][2]-v['owner_box'][0])):return []
    base.update(part={'hips':'lower','shoulders':'upper','head_center':'head'}[kind],task_type='human_head_pair' if kind=='head_center' else 'human_limb_pair')
    desc=v['owner_description']+'的'+v['target_description']
    ref={'hips':'双髋中点','shoulders':'双肩中点','head_center':'可见头部框中心'}[kind]
    return [dict(base,question_id=row['id']+'_body',question=desc+'属于其自身的左侧还是右侧？',frame='body',semantic_answer=v['body_side'],question_origin='paired_from_native'),dict(base,question_id=row['id']+'_screen',question=desc+'中心位于该人物'+ref+'的画面左侧还是画面右侧？',frame='screen',semantic_answer='left' if target<anchor else 'right',question_origin='paired_from_native')]


def human_rows(run):
    run=Path(run);cfg=json.loads((run/'config.json').read_text())
    rows=[r for r in read_jsonl(run/'packet.jsonl') if r['category']=='human']
    if cfg['scope']=='full':
        for r in read_jsonl(Path(cfg['data'])/'inventory.jsonl'):
            if r['disposition']=='reused' and any(x.get('observation') is None for x in r['reuse']):
                rows.append(dict(r,reuse_pairs=[dict(x['input'],image=r['image'],image_sha256=r['image_sha256']) for x in r['reuse'] if x.get('observation') is None]))
    return rows


def human_pairs(run,row):
    if 'reuse_pairs' in row:return row['reuse_pairs']
    ap=Path(run)/'items'/row['id']/'annotation.json'
    return make_pairs(row,json.loads(ap.read_text())) if ap.exists() else []


def human_candidates(run,env=ENV):
    from .tool_recovery_v5 import CandidateLocator, contact_sheet, parse_kind
    run=Path(run).resolve();c,_=check_run(run,env);rows=human_rows(run)
    tasks=[]
    for row in rows:
        if row['category']!='human':continue
        for r in human_pairs(run,row):
            target=run/'human_candidates'/(r['question_id']+'.json')
            if target.exists():continue
            try:
                if re.search('头部|眼睛|耳朵',r['question']):raise ValueError('head landmark backend unavailable')
                kind,family=parse_kind(r['question'])
            except ValueError:
                # Legacy human face questions have no validated limb-pose implementation.
                atom(target,dict(question_id=r['question_id'],status='unavailable',failure='unsupported_human_face_pose',public_question=r['question']));continue
            tasks.append((r,kind,family,target))
    with exclusive(run):
        if not tasks:atom(run/'human_candidates_status.json',dict(status='complete',new_candidates=0));return
        try:
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            cards=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
            free=[x.split(',')[0].strip() for x in cards.splitlines() if int(x.split(',')[1])<=200 and x.split(',')[0].strip() not in apps]
        except (OSError,subprocess.CalledProcessError):free=[]
        if not free:atom(run/'human_candidates_status.json',dict(status='resource_blocked',pending=len(tasks),reason='no_free_gpu',waiter=False));return
        gpu=free[0];os.environ['CUDA_VISIBLE_DEVICES']=gpu
        res=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text());assert sha256(res['pose']['path'])==res['pose']['sha256']
        locator=CandidateLocator(res['grounding'],res['pose']['path'],device='cuda:0');cache={};start=time.monotonic()
        for i,(r,kind,family,target) in enumerate(tasks):
            if sha256(r['image'])!=r['image_sha256']:raise ValueError('image changed')
            key=(r['image_sha256'],kind,family)
            with Image.open(r['image']) as im:
                im=im.convert('RGB')
                if key not in cache:cache[key]=locator.candidates(im,kind,family)
                record=cache[key];sheet=run/'human_candidates'/(r['question_id']+'.jpg');contact_sheet(im,record,sheet)
            atom(target,dict(question_id=r['question_id'],status='complete',record=record,sheet=str(sheet),sheet_sha256=sha256(sheet),public_question=r['question'],image_sha256=r['image_sha256']))
            atom(run/'human_candidates_status.json',dict(status='running',completed=i+1,total=len(tasks),gpu=gpu,host=socket.gethostname(),pid=os.getpid()))
        atom(run/'human_candidates_status.json',dict(status='complete',completed=len(tasks),gpu=gpu,seconds=time.monotonic()-start,unique_candidate_computations=len(cache)))


def human_tool(api,row):
    from .tool_recovery_v5 import SELECT_PROMPT, selected_tool
    from .visual_assistance import render
    pairs=human_pairs(api.run,row);results=[]
    for r in pairs:
        qid=r['question_id'];p=dict(public_packet(row),question=r['question']);cp=api.run/'human_candidates'/(qid+'.json')
        rec=dict(question_id=qid,status='unavailable',image=row['image'],failure='candidate_not_run',evidence_verified=False)
        if not cp.exists():results.append(rec);continue
        cand=json.loads(cp.read_text())
        if cand['status']!='complete':
            if cand['failure']=='unsupported_human_face_pose':
                face=animal_tool(api,dict(row,id=qid,question=r['question']))
                rec.update(face,question_id=qid,geometry_origin='api_estimate_human_face')
            else:rec['failure']=cand['failure']
            results.append(rec);continue
        assert sha256(cand['sheet'])==cand['sheet_sha256']
        s=api.call(qid,'tool_select',p,SELECT_PROMPT,images=[row['image'],cand['sheet']],text=r['question'])
        if s['status']=='ok':
            with Image.open(row['image']) as im:
                im=im.convert('RGB');t=selected_tool(cand['record'],s['value'].get('candidate_id'),im.size)
                dest=api.run/'views'/(qid+'.png');view=render(im,t,'V3',dest)
            rec.update(tool=t,view=view,proposed_image=str(dest),proposed_image_sha256=sha256(dest),failure=t.get('failure_kind'))
            if t['status']=='ok':
                a=api.call(qid,'tool_audit',p,AUDIT_PROMPT,images=[row['image'],str(dest)],text=r['question'])
                if a['status']=='ok' and a['value'].get('verdict')=='pass' and all(a['value'].get(k) is True for k in ('owner_ok','target_ok','anchors_ok')):rec.update(status='ok',image=str(dest))
                else:rec['failure']='audit_rejected_or_uncertain'
        results.append(rec)
    if any(x.get('failure')=='candidate_not_run' for x in results):return dict(id=row['id'],status='resource_blocked')
    result=dict(id=row['id'],status='complete',observations=results)
    atom(api.run/'items'/row['id']/'human_tool.json',result);return result


def human_tools(run,env=ENV):
    run=Path(run).resolve();_,cfg=check_run(run,env);api=Api(cfg,run)
    rows=[r for r in human_rows(run) if not (run/'items'/r['id']/'human_tool.json').exists()]
    with exclusive(run):
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,r in enumerate(pool.map(lambda r:human_tool(api,r),rows)):
                atom(run/'human_tools_status.json',dict(status='running',processed=i+1,total=len(rows),utc=now()))
        missing=sum(not (run/'items'/r['id']/'human_tool.json').exists() for r in rows)
        atom(run/'human_tools_status.json',dict(status='complete' if not missing else 'resource_blocked',pending=missing,processed=len(rows)))


def compile_results(run,env=ENV):
    run=Path(run).resolve();c,_=check_run(run,env);data=Path(c['data']);rows=read_jsonl(run/'packet.jsonl');dispositions=[];inputs=[];supervision=[];observations=[];cards=[]
    for r in rows:
        ap=run/'items'/r['id']/'annotation.json';ann=json.loads(ap.read_text()) if ap.exists() else {'status':'not_run'}
        pairs=make_pairs(r,ann) if ap.exists() else []
        stage='provisional' if pairs else 'unresolved' if ann['status']!='not_run' else 'not_run'
        dispositions.append(dict(id=r['id'],category=r['category'],label_status=stage,annotation_status=ann['status'],accepted=False,assistant_review_pending=True))
        for x in pairs:
            supervision.append(dict(question_id=x['question_id'],semantic_answer=x['semantic_answer'],accepted=False,label_origin='api_independent_review_provisional',evidence_verified=False))
            inputs.append({k:v for k,v in x.items() if k!='semantic_answer'})
        tp=run/'items'/r['id']/('tool.json' if r['category']=='animal' else 'human_tool.json');tool=json.loads(tp.read_text()) if tp.exists() else dict(status='not_run',image=r['image'])
        observations.append(dict(id=r['id'],observation=tool))
        view=tool.get('proposed_image',r['image'])
        if tool.get('observations'):view=tool['observations'][0].get('proposed_image',r['image'])
        cards.append('<article data-kind="'+stage+'"><h3>'+html.escape(r['id']+' '+r['category']+' '+stage)+'</h3><p>'+html.escape(ann.get('question',r['question']))+'</p><img loading="lazy" src="'+os.path.relpath(r['image'],run)+'"><img loading="lazy" src="'+os.path.relpath(view,run)+'"><pre>'+html.escape(json.dumps(ann.get('label'),ensure_ascii=False,indent=2))+'</pre></article>')
    for name,rr in [('dispositions',dispositions),('inputs_provisional',inputs),('supervision_provisional',supervision),('observations',observations)]:jsonl(run/(name+'.jsonl'),rr)
    page='<!doctype html><meta charset="utf-8"><title>全量标注待验收</title><style>img{max-width:45%;max-height:500px}article{border:1px solid #aaa;margin:12px;padding:12px}pre{white-space:pre-wrap}</style><h1>API结果：尚待实际助手抽查，不是最终接收</h1><select onchange="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.value!==\'all\'&&e.dataset.kind!==this.value)"><option value="all">全部</option><option>provisional</option><option>unresolved</option><option>not_run</option></select>'+''.join(cards)
    (run/'review.html').write_text(page)
    legacy={r['id']:r for r in read_jsonl(data/'legacy_answers.jsonl')}
    revisions=[]
    for row in rows:
        old=legacy.get(row['id']);ap=run/'items'/row['id']/'annotation.json'
        if not old or not ap.exists():continue
        ann=json.loads(ap.read_text());answer=ann.get('label',{}).get('semantic_answer') if ann.get('label') else None
        token=str(old['legacy_answer']).strip();idx=ord(token.upper())-ord('A') if len(token)==1 and token.upper() in 'ABCD' else -1
        prior=norm_answer(old['options'][idx]) if 0<=idx<len(old['options']) else norm_answer(token)
        revisions.append(dict(id=row['id'],legacy_answer=old['legacy_answer'],legacy_semantic=prior,provisional_semantic=answer,differs=(answer!=prior) if answer is not None else None,status=ann['status'],evidence_verified=False,note='Label disagreement, not model accuracy or verified correction. Old answer excluded from API calls.'))
    jsonl(run/'label_revision_candidates.jsonl',revisions)
    counts=Counter(r['label_status'] for r in dispositions);requests=tokens=unknown=0;seconds=0
    for p in (run/'items').glob('*/*_attempts/*.json'):
        x=json.loads(p.read_text());requests+=1;tokens+=x.get('raw',{}).get('usage',{}).get('total_tokens',0) or 0;unknown+=not bool(x.get('raw',{}).get('usage'));seconds+=x.get('seconds',0)
    summary=dict(status='awaiting_actual_assistant_review',scope=c['scope'],processed_images=len(rows),label_counts=counts,provisional_questions=len(inputs),api_requests=requests,reported_tokens=tokens,missing_usage=unknown,request_seconds_sum=seconds,evidence_verified=False,training_started=False)
    atom(run/'summary.json',summary)
    plan=json.loads((data/'spotcheck_plan.json').read_text());present={r['id'] for r in rows}
    required=[dict(g,status='pending',human_review=None,evidence_verified=False) for g in plan['groups'] if g['sample'] in present]
    atom(run/'required_reviews.json',dict(groups=required,policy='actual visual sample; any label/validity error expands whole group'))
    return summary


def publish(run,env=ENV):
    run=Path(run).resolve();c,_=check_run(run,env);assert c['scope']=='full'
    summary=compile_results(run,env);assert summary['label_counts'].get('not_run',0)==0
    for stage in ['labels','animal_tools','human_candidates','human_tools']:
        assert json.loads((run/(stage+'_status.json')).read_text())['status']=='complete', 'unrun/blocked stage: '+stage
    data=Path(c['data']);checks=read_jsonl(run/'assistant_checks.jsonl');byid={r['id']:r for r in checks};assert len(byid)==len(checks)
    for g in json.loads((data/'spotcheck_plan.json').read_text())['groups']:
        assert g['sample'] in byid, 'missing actual sample review'
        if any(byid.get(x,{}).get('label_error') or byid.get(x,{}).get('validity_error') or byid.get(x,{}).get('tool_error') for x in g['members']):assert set(g['members'])<=set(byid), 'missing full-group review'
    for x in checks:
        assert x['reviewer_kind']=='assistant' and x['human_review'] is None and x['evidence_verified'] is False
        assert x['visual_reviewed'] is True and x['decision'] in ('accept','reject','unresolved')
        assert x['annotation_sha256']==sha256(run/'items'/x['id']/'annotation.json')
    inv=read_jsonl(data/'inventory.jsonl');pending={r['id']:r for r in inv if r['disposition']=='pending'}
    isolation=json.loads(Path('artifacts/pipeline_full_v1/inventory_audit/audit.json').read_text())
    assert isolation['inventory_sha256']==sha256(data/'inventory.jsonl')
    blocked=set(isolation['training_exclusion_ids'])
    input_rows=read_jsonl(run/'inputs_provisional.jsonl');labels={r['question_id']:r for r in read_jsonl(run/'supervision_provisional.jsonl')}
    output=[];gold=[];reused=0
    for r in inv:
        for old in r.get('reuse',[]):
            output.append(dict(old['input'],image=r['image'],image_sha256=r['image_sha256'],historical_image_reference=old['input']['image']));gold.append(old['supervision']);reused+=1
    for r in input_rows:
        check=byid.get(r['pair_id'],{});ok=check.get('decision') not in ('reject','unresolved')
        if ok:output.append(dict(r,accepted=True,training_eligible=pending[r['pair_id']]['training_eligible'] and r['pair_id'] not in blocked and pending[r['pair_id']]['split']=='train'));gold.append(dict(labels[r['question_id']],accepted=True))
    # Existing immutable records are referenced, not relabeled. A new final folder prevents overwrite.
    final=data/'final';assert not final.exists();final.mkdir()
    assert len({x['question_id'] for x in output})==len(output)
    jsonl(final/'inputs.jsonl',output);jsonl(final/'supervision.jsonl',gold)
    inventory_by_id={r['id']:r for r in inv}
    reuse_sources={x['input']['question_id']:r for r in inv for x in r.get('reuse',[])}
    eligibility=[]
    for r in output:
        sid=r.get('pair_id',r.get('sample_id',''));source=reuse_sources.get(r['question_id'],inventory_by_id.get(sid,{}));sid=source.get('id',sid)
        eligibility.append(dict(question_id=r['question_id'],training_eligible=source.get('training_eligible',False) and sid not in blocked and source.get('split')=='train',source_split=source.get('split'),historical_record_preserved=True))
    jsonl(final/'training_eligibility.jsonl',eligibility)
    jsonl(final/'human_inputs.jsonl',[r for r in output if r.get('category','human')=='human'])
    jsonl(final/'animal_inputs.jsonl',[r for r in output if r.get('category')=='animal'])
    observations=[]
    for r in inv:
        if r['disposition']=='reused':
            for old in r['reuse']:
                if old.get('observation') is not None:observations.append(old['observation'])
                else:
                    t=json.loads((run/'items'/r['id']/'human_tool.json').read_text())
                    observations.extend(x for x in t['observations'] if x['question_id']==old['input']['question_id'])
    for r in read_jsonl(run/'observations.jsonl'):observations.append(r)
    jsonl(final/'observations_raw_index.jsonl',observations)
    obs_by_q={}
    for r in observations:
        if 'question_id' in r:obs_by_q[r['question_id']]=r if 'observation' in r else dict(question_id=r['question_id'],observation=r)
        elif 'id' in r:
            obs=r['observation']
            if 'observations' in obs:
                for x in obs['observations']:obs_by_q[x['question_id']]=dict(question_id=x['question_id'],observation=x)
            else:obs_by_q[r['id']+'_native']=dict(question_id=r['id']+'_native',observation=obs)
    withdrawn_tools={qid for check in checks for qid in check.get('tool_reject_question_ids',[])}
    unified=[]
    for r in output:
        assert r['question_id'] in obs_by_q, 'missing observation status'
        item=obs_by_q[r['question_id']];ob=item['observation'];image=ob.get('image',ob.get('view',{}).get('image',r['image'])) if ob.get('status')=='ok' else r['image']
        status=ob['status']
        if r['question_id'] in withdrawn_tools:status='unavailable';image=r['image'];item=dict(item,assistant_tool_rejected=True)
        assert Path(image).is_file()
        unified.append(dict(question_id=r['question_id'],status=status,image=image,image_sha256=sha256(image),detail=item,evidence_verified=False))
    jsonl(final/'observations.jsonl',unified)
    disp={r['id']:r for r in read_jsonl(run/'dispositions.jsonl')}
    jsonl(final/'dispositions.jsonl',[dict(id=r['id'],category=r['category'],disposition=r['disposition'],new_result=disp.get(r['id']),review=byid.get(r['id'])) for r in inv])
    jsonl(final/'animal_native_inputs.jsonl',[r for r in output if r.get('category')=='animal' and r.get('question_origin')=='original'])
    jsonl(final/'animal_generated_inputs.jsonl',[r for r in output if r.get('category')=='animal' and r.get('question_origin')=='generated'])
    atom(final/'manifest.json',dict(artifacts={p.name:sha256(p) for p in final.iterdir() if p.is_file()},status='complete',run=str(run),images=len(inv),accepted_questions=len(output),reused_questions=reused,inputs_sha256=sha256(final/'inputs.jsonl'),supervision_sha256=sha256(final/'supervision.jsonl'),review_sha256=sha256(run/'assistant_checks.jsonl'),evidence_verified=False,independent_final=False,training_started=False))
