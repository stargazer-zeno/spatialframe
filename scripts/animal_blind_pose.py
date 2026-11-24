"""Run the preregistered, question-blind quadruped pose pilot on 64 training sources.

Usage: animal_blind_pose.py RUN prepare|collect|score. prepare binds the model,
public images, existing question-guided localization and comparator predictions.
collect sends only original pixels to the same approved provider and freezes local
predictions. score is the only stage that opens labels. Full raw receipts stay on NAS.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from mirrorframe.annotation_transport import transport_image
from mirrorframe.io import read_jsonl, sha256
from mirrorframe import pipeline_full as core


TRAIN = Path('data/annotations/native_final_review_v2')
GAIN = Path('artifacts/runs/native_gain_gate_20261124T154544Z_pengxingchen-91')
TRAJ = Path('artifacts/runs/unified_traj_20261123T053423Z_pengxingchen-91')
SEMANTIC = Path('/root/nas/spatialframe_tasks/native-semantic-replication-v1/artifacts/runs/semantic_gain_20261124T160725Z_pengxingchen-91')
ID_HASH = '8d13cfcfd0b23d81d69b280eea7069caa4cd40bf9a91cb6008e8cc3417bd0488'
PAWS = ('left_front', 'right_front', 'left_hind', 'right_hind')
TEXT = 'Identify visible anatomical paw-center locations for the sole unambiguous quadruped in this image.'
PROMPT = """You are an anatomical landmark detector. You see a single original photograph only.
Locate the distal contact/terminal paw, hoof, or toe center of each visibly identifiable
foot of ONE unambiguous quadruped. Anatomical left and right are the animal's own.
Do not equate image left/right with anatomical left/right; use the torso, head and
limb attachments. A hidden, inseparable or anatomically uncertain foot MUST be null.
If there is no unique identifiable animal, mark subject_status ambiguous and all feet null.
Give estimated center coordinates on a 0 to 1000 scale in each dimension separately,
x increases rightward, y downward. The four slots always describe this same subject.
Return only a JSON object of EXACTLY this structure (replace each null with [x,y]
only where confidently visible; use no other keys or text):
{"subject_status":"single or ambiguous","left_front":null,"right_front":null,"left_hind":null,"right_hind":null}."""


def read(path):
    return json.loads(Path(path).read_bytes())


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Frozen artifact changed: {path}')
    else:
        core.atom(path, value)


def identities():
    from mirrorframe import annotation_transport, vlm_review_api
    return {str(Path(p).resolve()):sha256(p) for p in
            (__file__, core.__file__, annotation_transport.__file__, vlm_review_api.__file__,
             TRAIN/'train_inputs.jsonl', GAIN/'train_input.json', TRAJ/'queue.jsonl',
             TRAJ/'protocol.json', SEMANTIC/'train_inputs.json', SEMANTIC/'heads_freeze.json')}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def checked_config():
    cfg=core.load_config(core.ENV)
    if (cfg['VLM_MODEL'], cfg['VLM_BASE_URL'].rstrip('/')) != ('gemini-3.8-flash','https://api.mixrouter.com/v1'):
        raise ValueError('Configured provider or model differs from the frozen provider')
    return cfg


def pose_points(value):
    """Reject malformed or contradictory structured receipts, preserving explicit nulls."""
    if not isinstance(value,dict) or set(value) != {'subject_status', *PAWS}:
        raise ValueError('pose_schema')
    if value['subject_status'] not in ('single','ambiguous'):
        raise ValueError('subject_status')
    points={}
    for name in PAWS:
        xy=value[name]
        if xy is None:
            continue
        if value['subject_status'] != 'single':
            raise ValueError('ambiguous_subject_with_coordinates')
        if not isinstance(xy,list) or len(xy)!=2 or not all(
                type(n) in (int,float) and math.isfinite(n) and 0<=n<=1000 for n in xy):
            raise ValueError('coordinate_schema')
        points[name]=xy
    return points


def select_public(rows, metadata):
    entries=[]
    for row in rows:
        m=metadata[row['id']]
        if any(row[k]!=m[k] for k in ('image','question','options')):
            raise ValueError('training public input differs')
        if m['category']=='animal' and len(row['options'])==4:
            digest=hashlib.sha256(('20260920:'+m['image_sha256']).encode()).hexdigest()
            entries.append((digest,row['id'],m))
    entries.sort(key=lambda item:item[:2])
    chosen=[]; seen_images=set(); seen_sources=set(); skipped=[]
    for _,key,m in entries:
        if m['source_group'] in seen_sources or m['image_sha256'] in seen_images:
            skipped.append(key)
            continue
        chosen.append(key)
        seen_images.add(m['image_sha256']); seen_sources.add(m['source_group'])
        if len(chosen)==64:
            break
    return chosen, skipped, len(entries)


def option_identity(option):
    words=re.sub(r'^[A-D][.)]\s*','',option,flags=re.I).lower().split()
    sides=[w for w in words if w in ('left','right')]
    axes=[('hind' if w in ('hind','rear','back','posterior') else 'front')
          for w in words if w in ('front','fore','hind','rear','back','posterior')]
    if len(sides)==len(axes)==1:
        return sides[0]+'_'+axes[0]
    return None


def match(points, box, options):
    if box is None:
        return None,'target_unavailable'
    x1,y1,x2,y2=box
    hits=[name for name,(x,y) in points.items() if x1<=x<=x2 and y1<=y<=y2]
    if len(hits)!=1:
        return None,'multiple_feet_in_box' if hits else 'no_named_foot_in_box'
    identities=[option_identity(o) for o in options]
    if set(identities)!=set(PAWS):
        return None,'ambiguous_option_mapping'
    return identities.index(hits[0]),'unique_match'


def fetch_target(item, bank, cfg, run):
    """Verify the original live question/image request, validated geometry and its rendered audit."""
    key=item['id']
    h={}
    def checked(path):
        h[str(Path(path).resolve())]=sha256(path)
        return read(path)
    if not all(item[x]==bank[x] for x in ('image','question','options','image_sha256')):
        raise ValueError('historical_question_or_image_mismatch')
    outer=checked(TRAJ/'results'/(key+'.json'))
    if h[str((TRAJ/'results'/(key+'.json')).resolve())]!=item['tool_record_sha256'] or outer['id']!=key:
        raise ValueError('tool_record_identity')
    obs=outer['observation']
    if obs['status']!='ok':
        return None,obs.get('failure','historical_unavailable'),h
    base=TRAJ/'items'/key
    if checked(base/'tool.json')!=obs or obs.get('geometry_origin')!='api_pixel_estimate' or obs['id']!=key:
        raise ValueError('animal_tool_identity')
    source=item['image']
    view=obs['image']
    if sha256(view)!=obs['proposed_image_sha256'] or sha256(view)!=item['marked_sha256'] or obs['evidence_verified'] is not False:
        raise ValueError('marked_view_identity')
    geo=checked(base/'pixel_geometry.json'); aud=checked(base/'pixel_audit.json'); normalized=checked(base/'normalized_geometry.json')
    orig_tx,w,ht=transport_image(source,run/'transport')
    mark_tx,_,_=transport_image(view,run/'transport')
    old_prompt=core.TOOL_PROMPT.replace('Coordinates normalized 0..1000.', f'Coordinates are PIXELS of the supplied {w} by {ht} image, NOT normalized.')
    old_prompt+=f'\nAlso output coordinate_space="pixel", image_size=[{w},{ht}]. Origin [0,0] is top-left; bottom-right is [{w},{ht}]. Every x must be in [0,{w}], every y in [0,{ht}]. Use [xmin,ymin,xmax,ymax] boxes. Locate the whole animal owner, not just its head. Return only JSON.'
    for record,prompt,images in ((geo,old_prompt,[orig_tx]),(aud,core.AUDIT_PROMPT,[orig_tx,mark_tx])):
        binding=core.digest(dict(text=item['question'],prompt=prompt,images=[sha256(p) for p in images],model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL']))
        if record['status']!='ok' or record['binding']!=binding:
            raise ValueError('historical_request_binding')
    verdict=aud['value']
    if verdict.get('verdict')!='pass' or not all(verdict.get(k) is True for k in ('owner_ok','target_ok','anchors_ok')):
        raise ValueError('historical_render_audit')
    if normalized['source_sha256']!=h[str((base/'pixel_geometry.json').resolve())]:
        raise ValueError('geometry_source')
    value=geo['value']; n=normalized['value']
    if value['coordinate_space']!='pixel' or value['image_size']!=[w,ht] or value['status']!='ok':
        raise ValueError('geometry_coordinate_system')
    if n['target_visibility']!='visible' or value['target_visibility']!='visible':
        return None,'target_not_visible',h
    box=n['target_box']
    calc=[v*1000/(ht if i%2 else w) for i,v in enumerate(value['target_box'])]
    if len(box)!=4 or not np.allclose(box,calc,rtol=0,atol=1e-7) or not (0<=box[0]<box[2]<=1000 and 0<=box[1]<box[3]<=1000):
        raise ValueError('geometry_rescaling')
    return box,'visible_target',h


def prepare(run):
    cfg=checked_config()
    inputs=read_jsonl(TRAIN/'train_inputs.jsonl')
    metadata={r['id']:r for r in read(GAIN/'train_input.json')}
    refs={r['id']:r for r in read(SEMANTIC/'train_inputs.json')}
    bank={r['id']:r for r in read_jsonl(TRAJ/'queue.jsonl')}
    if len(inputs)!=2247 or {r['id'] for r in inputs}!=set(metadata) or set(refs)!=set(metadata):
        raise ValueError('training_release')
    ids,skipped,population=select_public(inputs,metadata)
    if len(ids)!=64 or hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=ID_HASH:
        raise ValueError('preregistered 64-source panel differs')
    queue=[]
    for key in ids:
        m=metadata[key]; r=refs[key]
        if r['options']!=m['options'] or r['source_group']!=m['source_group'] or sha256(m['image'])!=m['image_sha256']:
            raise ValueError('source or reference identity')
        try:
            box,reason,h=fetch_target(m,bank[key],cfg,run)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            box=None;reason='binding_failed:'+str(exc);h={}
        if sorted(map(option_identity,m['options']))!=sorted(PAWS):
            raise ValueError('training option axis')
        tx,_,_=transport_image(m['image'],run/'transport')
        queue.append(dict(id=key,source_group=m['source_group'],image=m['image'],image_sha256=m['image_sha256'],
                          transport=tx,transport_sha256=sha256(tx),question_sha256=core.digest(m['question']),
                          options=m['options'],direct=r['direct'],parent=r['parent'],box=box,target_status=reason,tool_files=h))
    immutable(run/'queue.json',queue)
    immutable(run/'protocol.json',dict(train_population=len(inputs),eligible=population,skipped_before_freeze=skipped,
              seed=20260920,id_sequence_sha256=ID_HASH,queue=sha256(run/'queue.json'),bindings=identities(),
              model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],prompt=PROMPT,text=TEXT,smoke=ids[:4],
              rule='single named center inside closed visible target box',source_commit=subprocess.check_output(
              ['git','rev-parse','HEAD'],text=True).strip(),evidence_verified=False))
    print('FROZEN',len(queue),Counter(r['target_status'] for r in queue),flush=True)


def collect(run):
    cfg=checked_config(); protocol=read(run/'protocol.json')
    if protocol['bindings']!=identities() or sha256(run/'queue.json')!=protocol['queue']:
        raise ValueError('code or inputs changed since freeze')
    queue=read(run/'queue.json'); api=core.Api(cfg,run)
    def observation(row):
        image=row['transport']
        if sha256(image)!=row['transport_sha256']:
            raise ValueError('transport_image_changed')
        # No identifier, path, question, option, or historic geometry enters request content.
        rec=api.call(row['id'],'blind_pose',{'image':image},PROMPT,images=[image],text=TEXT)
        binding=core.digest(dict(text=TEXT,prompt=PROMPT,images=[row['transport_sha256']],model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL']))
        if rec['binding']!=binding:
            raise ValueError('pose_request_binding')
        points={};status='technical_error';action=None;reason='pose_technical_error'
        if rec['status']=='ok':
            try:
                points=pose_points(rec['value'])
                status='ok' if points else 'no_visible_named_landmarks'
                action,reason=match(points,row['box'],row['options'])
            except ValueError as exc:
                status='invalid_pose_schema'; reason=str(exc)
        if row['box'] is None:
            reason=row['target_status']
        pred=dict(id=row['id'],source_group=row['source_group'],image_sha256=row['image_sha256'],
                  target_status=row['target_status'],pose_status=status,points=points,match=action,reason=reason,
                  direct=row['direct'],parent=row['parent'],augmented_direct=row['direct'] if action is None else action,
                  augmented_parent=row['parent'] if action is None else action,
                  receipt_sha256=sha256(run/'items'/row['id']/'blind_pose.json'))
        immutable(run/'blind'/f"{row['id']}.json",pred)
        return pred
    results=[]
    for stage,subset in [('smoke',queue[:4]),('full',queue[4:])]:
        core.atom(run/'status.json',dict(stage=stage,status='running',utc=timestamp()))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for row in pool.map(observation,subset):
                results.append(row)
                print(stage,len(results),row['pose_status'],row['reason'],flush=True)
        if stage=='smoke' and all(r['pose_status'] in ('technical_error','invalid_pose_schema') for r in results):
            raise RuntimeError('All four real smoke receipts failed protocol; retaining attempts')
    immutable(run/'predictions.json',results)
    freeze=run/'predictions_freeze.json'
    if not freeze.exists():
        core.atom(freeze,dict(utc=timestamp(),predictions=sha256(run/'predictions.json'),
                  protocol=sha256(run/'protocol.json'),rows=len(results)))
    print('FROZEN_PREDICTIONS',sha256(run/'predictions.json'),flush=True)


def score(run):
    frozen=read(run/'predictions_freeze.json')
    if frozen['rows']!=64 or frozen['predictions']!=sha256(run/'predictions.json') or frozen['protocol']!=sha256(run/'protocol.json'):
        raise ValueError('missing or altered blinded predictions')
    preds=read(run/'predictions.json')
    if len({r['source_group'] for r in preds})!=64 or len({r['id'] for r in preds})!=64:
        raise ValueError('invalid denominator')
    gold={r['id']:r for r in read_jsonl(TRAIN/'train_gold.jsonl')}
    rows=[dict(r,gold='ABCD'.index(gold[r['id']]['answer'])) for r in preds]
    results={}
    for name in ('direct','parent'):
        before=np.array([r[name]==r['gold'] for r in rows])
        after=np.array([r['augmented_'+name]==r['gold'] for r in rows])
        diff=after.astype(int)-before
        # Sampling rows equals sampling source groups because all 64 source groups are distinct.
        samples=np.random.default_rng(20260920).integers(0,64,(2000,64))
        results[name]=dict(correct=int(before.sum()),augmented=int(after.sum()),fixed=int((diff>0).sum()),
                   broken=int((diff<0).sum()),difference_pp=float(diff.mean()*100),
                   ci95_pp=list(np.percentile(diff[samples].mean(axis=1)*100,[2.5,97.5])))
    matches=[r for r in rows if r['match'] is not None]
    attempts=list((run/'items').glob('*/blind_pose_attempts/*.json'))
    calls=[read(p) for p in attempts];usage=Counter()
    for call in calls:
        for k,v in call.get('raw',{}).get('usage',{}).items():
            if isinstance(v,int):
                usage[k]+=v
    totals=dict(rows=64,possible=read(run/'protocol.json')['eligible'],unique_sources=64,
                valid_target=sum(r['target_status']=='visible_target' for r in rows),
                landmark_images=sum(bool(r['points']) for r in rows),match_total=len(matches),
                match_correct=sum(r['match']==r['gold'] for r in matches),comparisons=results,
                pose_status=dict(Counter(r['pose_status'] for r in rows)),dispositions=dict(Counter(r['reason'] for r in rows)),
                api_attempts=len(calls),usage=dict(usage),request_seconds=sum(c.get('seconds',0) for c in calls),
                gold_sha256=sha256(TRAIN/'train_gold.jsonl'),prediction_freeze=frozen,evidence_verified=False)
    immutable(run/'scored.json',rows);immutable(run/'metrics.json',totals)
    core.atom(run/'status.json',dict(stage='scored',status='complete',utc=timestamp()))
    print(json.dumps(totals,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('stage',choices=['prepare','collect','score'])
    args=p.parse_args();run=args.run.resolve()
    with core.exclusive(run):
        try:
            {'prepare':prepare,'collect':collect,'score':score}[args.stage](run)
        except Exception as error:
            core.atom(run/'status.json',dict(stage=args.stage,status='failed',error=type(error).__name__+': '+str(error),utc=timestamp()))
            raise
