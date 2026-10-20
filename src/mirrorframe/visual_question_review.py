"""Validate human receipts and export versioned pending/accepted question data.

Usage: python -m mirrorframe.visual_question_review --receipt FILE [--parent DIR].
The browser exports complete checked snapshots; this importer reuses the frozen
annotation_sampling group rules, preserves receipt chains, and changes only
revised question identities. No receipt is created or confirmed automatically.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

from PIL import Image
from .annotation_sampling import disposition
from .geometry import box_valid, screen_relation
from .io import read_jsonl, write_json, write_jsonl, sha256
from .visual_questions import ROOT, PREP, digest, question_key, validate, load


def snapshots(root=ROOT):
    rows=read_jsonl(root/'inputs.jsonl')
    labels={r['question_id']:r for r in read_jsonl(root/'supervision.jsonl')}
    geometries={r['pair_id']:r['geometry'] for r in read_jsonl(root/'review_geometry.jsonl')}
    result={}
    for r in rows:
        if r['split'] not in ('new_train','new_eval'):
            continue
        if r['pair_id'] not in result:
            g=geometries[r['pair_id']]
            result[r['pair_id']]=dict(questions={},answers={},
                owner_box=g['owner_box'],target_box=g['target_box'],
                keypoints={k:v['position'] if isinstance(v,dict) else v for k,v in g['keypoints'].items()})
        result[r['pair_id']]['questions'][r['frame']]=r['question']
        result[r['pair_id']]['answers'][r['frame']]=labels[r['question_id']]['semantic_answer']
    return result


def validate_snapshot(s, row):
    if set(s)!={'questions','answers','owner_box','target_box','keypoints'}:
        raise ValueError('unexpected review snapshot fields')
    if set(s['questions'])!={'body','screen'} or set(s['answers'])!={'body','screen'}:
        raise ValueError('both frames required')
    if any(not isinstance(q,str) or not q.strip() for q in s['questions'].values()):
        raise ValueError('blank formal question')
    if any(a not in ('left','right') for a in s['answers'].values()):
        raise ValueError('unresolved identity/answer')
    with Image.open(row['image']) as im: w,h=im.size
    for key in ('owner_box','target_box'):
        if not box_valid(s[key],w,h):raise ValueError('invalid '+key)
    keys={side+'_'+joint for side in ('left','right') for joint in ('shoulder','elbow','wrist','hip','knee','ankle')}
    if set(s['keypoints'])!=keys:raise ValueError('keypoint schema mismatch')
    for p in s['keypoints'].values():
        if p is not None and (not isinstance(p,list) or len(p)!=2 or
            any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in p)
            or not (0<=p[0]<=w and 0<=p[1]<=h)):
            raise ValueError('invalid keypoint')
    joint='shoulder' if row['part']=='upper' else 'hip'
    anchors=[s['keypoints'][side+'_'+joint] for side in ('left','right')]
    if any(a is None for a in anchors):raise ValueError('missing required anchors')
    anchor=[sum(a[i] for a in anchors)/2 for i in (0,1)]
    screen=screen_relation(s['target_box'],anchor,max(2,.02*(s['owner_box'][2]-s['owner_box'][0])))
    if screen!=s['answers']['screen'] or screen=='unknown':
        raise ValueError('screen answer and geometry disagree')
    x1,y1,x2,y2=s['owner_box'];t=s['target_box']
    if not (x1<=(t[0]+t[2])/2<=x2 and y1<=(t[1]+t[3])/2<=y2):
        raise ValueError('target not associated with owner')


def apply_receipts(rows, labels, geos, base, plan, receipts, previous=None):
    """Pure transition used by CLI/tests. Actual human submissions only."""
    checks=deepcopy(previous or {})
    by_pair={r['pair_id']:r for r in rows}
    changed=set()
    current=deepcopy(base)
    for receipt in receipts:
        sid=receipt.get('pair_id')
        if sid not in base or sid in changed:raise ValueError('unknown or duplicate receipt pair')
        if receipt.get('base_snapshot_sha256')!=digest(base[sid]):raise ValueError('stale review snapshot')
        if not isinstance(receipt.get('reviewer_id'),str) or not receipt['reviewer_id'].strip():
            raise ValueError('actual reviewer required')
        if not isinstance(receipt.get('reviewed_at'),str) or not receipt['reviewed_at']:
            raise ValueError('review time required')
        decision=receipt.get('decision')
        if decision not in ('confirmed','corrected','invalid'):raise ValueError('explicit decision required')
        snapshot=receipt.get('snapshot')
        error=(decision!='confirmed' or bool(checks.get(sid,{}).get('significant_error')))
        if decision=='confirmed' and snapshot!=base[sid]:
            raise ValueError('modified item must be recorded as corrected')
        if decision!='invalid':
            validate_snapshot(snapshot,by_pair[sid])
            current[sid]=snapshot
        elif not receipt.get('notes','').strip():
            raise ValueError('invalid item needs reason')
        checks[sid]=dict(reviewer_id=receipt['reviewer_id'],reviewed_at=receipt['reviewed_at'],
            significant_error=error,resolved=decision!='invalid',decision=decision,
            snapshot_sha256=digest(snapshot),notes=receipt.get('notes',''))
        changed.add(sid)
    states={r['sample_id']:r for r in disposition(plan,checks)}
    inputs=deepcopy(rows); targets=deepcopy(labels); geometry=deepcopy(geos)
    for r in inputs:
        if r['pair_id'] in current:
            r['question']=current[r['pair_id']]['questions'][r['frame']]
            r['question_version']=question_key(r)
            r['accepted']=states[r['pair_id']]['group_passed']
    by_id={r['question_id']:r for r in inputs}
    for r in targets:
        item=by_id[r['question_id']]
        if item['pair_id'] in current:
            r['semantic_answer']=current[item['pair_id']]['answers'][item['frame']]
            r['question_version']=item['question_version'];r['accepted']=item['accepted']
            r['human_review']=checks.get(item['pair_id'])
            r['group_approval']=states[item['pair_id']]
            r['label_origin']=states[item['pair_id']]['label_origin']
    for g in geometry:
        sid=g['pair_id']
        if sid in current:
            s=current[sid]
            g['geometry']=dict(g['geometry'],owner_box=s['owner_box'],target_box=s['target_box'],
                keypoints={k:dict(position=p,available=p is not None,confidence=None,
                    origin='human_receipt' if sid in changed else 'preserved_review')
                    for k,p in s['keypoints'].items()})
            g['accepted']=states[sid]['group_passed'];g['human_review']=checks.get(sid)
    validate(inputs)
    return inputs,targets,geometry,checks,list(states.values())


def ingest(path, parent=ROOT):
    parent=Path(parent)
    load(parent)  # Verify the complete parent snapshot before accepting a receipt.
    bundle=json.loads(Path(path).read_text())
    plan=json.loads((ROOT/'spotcheck_plan.json').read_text())
    if bundle.get('plan_sha256')!=sha256(ROOT/'spotcheck_plan.json'):
        raise ValueError('wrong frozen plan')
    if bundle.get('parent_manifest_sha256')!=sha256(parent/'manifest.json'):
        raise ValueError('wrong parent version')
    receipts=bundle.get('receipts')
    if not isinstance(receipts,list) or not receipts:raise ValueError('no actual receipts')
    rows=read_jsonl(parent/'inputs.jsonl');labels=read_jsonl(parent/'supervision.jsonl')
    geos=read_jsonl(parent/'review_geometry.jsonl')
    previous=json.loads((parent/'checks.json').read_text()) if (parent/'checks.json').exists() else {}
    inputs,targets,geometry,checks,states=apply_receipts(rows,labels,geos,snapshots(parent),plan,receipts,previous)
    out=ROOT/'revisions'/digest(dict(parent=sha256(parent/'manifest.json'),receipt=bundle))[:20]
    if out.exists():raise FileExistsError('receipt already imported')
    out.mkdir(parents=True)
    write_json(out/'receipt.json',bundle)
    for name,value in [('inputs.jsonl',inputs),('supervision.jsonl',targets),('review_geometry.jsonl',geometry),
                       ('group_states.jsonl',states),('formal_train_inputs.jsonl',[r for r in inputs if r['accepted'] and r['split'] in ('old_train','new_train')])]:
        write_jsonl(out/name,value)
    write_json(out/'checks.json',checks)
    # Reserve replacements without relabelling anything or moving eval sources.
    # Future execution uses the existing preannotation workflow on this exact
    # remaining queue prefix; invalid originals and their receipt remain here.
    from collections import Counter
    by_pair={r['pair_id']:r for r in inputs}
    need=Counter(by_pair[sid]['part'] for sid,c in checks.items()
                 if not c['resolved'] and by_pair[sid]['split']=='new_train')
    processed={r['sample_id'] for r in read_jsonl(PREP/'pending_packet.jsonl')}
    queue=read_jsonl(PREP/'queue.jsonl')
    requested=[]
    for part,n in sorted(need.items()):
        pool=[r for r in queue if r['destination']=='train' and
              r['part']=='human_'+part+'_limb' and r['sample_id'] not in processed]
        requested.extend(pool[:n])
    write_json(out/'replacement_request.json',dict(status='not_executed',needed_by_limb=dict(need),
        candidates=requested,queue_sha256=sha256(PREP/'queue.jsonl'),
        processed_snapshot_sha256=sha256(PREP/'pending_packet.jsonl'),
        policy='Continue original train stratum prefixes; no model-answer selection or cross-split transfer'))
    old={r['question_id']:r for r in rows}
    frozen=json.loads((ROOT/'manifest.json').read_text())
    write_json(out/'manifest.json',dict(parent=str(parent),parent_sha256=sha256(parent/'manifest.json'),
        receipt_sha256=sha256(out/'receipt.json'),plan_sha256=sha256(ROOT/'spotcheck_plan.json'),
        revised_question_ids=[r['question_id'] for r in inputs if r['question_version']!=old[r['question_id']]['question_version']],
        human_checked=len(checks),approved_groups=len({s['group'] for s in states if s['group_passed']}),
        accepted_new_pairs=sum(s['group_passed'] for s in states),
        unresolved_pairs=[sid for sid,c in checks.items() if not c['resolved']],
        replacement_order_source=str(PREP/'queue.jsonl'),
        replacement_policy='Unresolved invalid new-train sources remain unaccepted; any replacement must continue the preserved stratum queue, never resample this plan',
        backend=frozen['backend'],smoke_pair_ids=frozen['smoke_pair_ids'],
        artifacts={p.name:sha256(p) for p in out.iterdir()},evidence_verified=False))
    print(out)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--receipt',required=True)
    p.add_argument('--parent',default=str(ROOT));a=p.parse_args();ingest(a.receipt,a.parent)
