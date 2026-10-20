"""Independently audit actual pending data, frozen inputs and automatic views.

Usage: python scripts/check_visual_prep_delivery.py after completing the queue
and visual reviews. Reads original pixels, immutable raw, reviewed labels and
cached views; emits checks, a pending-only delivery manifest and sampling plan.
No answer prediction, automatic acceptance or human evidence is produced.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import socket
import subprocess
from PIL import Image
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from mirrorframe.annotation_sampling import make_plan
from mirrorframe.visual_prep_batches import combined,batches

ROOT=Path('data/annotations/visual_assistance_prep_v1')
ART=Path('artifacts/visual_assistance_prep_v1')
VARIANTS=('C0','T','V1','V2','V3','V4','VT')

def check(condition,message):
    if not condition:raise ValueError(message)

def main():
    frozen=json.loads((ROOT/'manifest.json').read_text())
    for path,digest in frozen['preserved_inputs'].items():check(sha256(path)==digest,'changed frozen input '+path)
    for name,digest in frozen['artifacts'].items():check(sha256(ROOT/name)==digest,'changed original freeze '+name)
    blind,selection,raw=combined();by_id={r['sample_id']:r for r in blind};selected={r['sample_id']:r for r in selection}
    packet=read_jsonl(ROOT/'pending_packet.jsonl');labels={r['sample_id']:r for r in read_jsonl(ROOT/'supervision.jsonl')}
    views=read_jsonl(ART/'candidate_views.jsonl');cached={r['sample_id']:r for r in views}
    overlays={r['sample_id']:r for r in json.loads((ART/'reviewed_images.json').read_text())}
    check(set(cached)==set(by_id)=={r['sample_id'] for r in packet},'coverage mismatch')
    check(len(packet)==len(cached)==len(views),'duplicate records')
    old=[]
    for name in ('pairs.jsonl','reserve_pairs.jsonl'):old+=read_jsonl(Path('data/annotations/assisted_reviewed_v3')/name)
    old_groups={r['source_group'] for r in old};old_ids={r['pair_id'] for r in old}
    check(not old_groups.intersection(r['source_group'] for r in selection),'old source leakage')
    check(not old_ids.intersection(by_id),'old pair leakage')
    check(len({r['source_group'] for r in selection})==len(selection),'new duplicate source')
    check(len({r['sha256'] for r in selection})==len(selection),'new duplicate pixels')
    near={r[k] for r in read_jsonl('data/annotations/expansion_v1/near_candidates.jsonl') for k in ('a','b')}
    check(not set(by_id).intersection(near),'quarantine leakage')
    queue=read_jsonl(ROOT/'queue.jsonl');processed=set(by_id)
    counts=Counter(r['destination']+'/'+r['part'] for r in packet if r['valid_pending_pair'])
    exhaustion={}
    for split,quota in [('train',160),('internal_eval',50)]:
        for part in ('human_upper_limb','human_lower_limb'):
            key=split+'/'+part;pool=[r for r in queue if r['destination']==split and r['part']==part]
            used=[r['sample_id'] for r in selection if r['destination']==split and r['part']==part]
            check(used==[r['sample_id'] for r in pool[:len(used)]],'nonsequential stratum '+key)
            remain=sum(r['sample_id'] not in processed for r in pool)
            check(counts[key]<=quota,'overfilled quota '+key)
            check(counts[key]==quota or remain==0,'unfinished replacement stratum '+key)
            exhaustion[key]=dict(target=quota,valid_pending=counts[key],processed=len(used),remaining_queue=remain,shortfall=quota-counts[key])
    original_raw=json.loads((ART/'preannotation_execution.json').read_text())
    # Original identity and each replacement bind raw to the actual complete run.
    initial=json.loads((ART/'preannotation_identity.json').read_text())
    initial_run=Path(original_raw.get('path',original_raw.get('run','')))
    if (initial_run/'predictions.jsonl').exists():check(sha256(initial_run/'predictions.jsonl')==sha256(ART/'preannotation_predictions.jsonl'),'changed initial raw')
    for batch in batches():
        check(batch['status']=='preannotated','unfinished batch')
        check(sha256(Path(batch['run'])/'predictions.jsonl')==batch['raw_sha256'],'changed replacement raw')
        check(json.loads((Path(batch['run'])/'status.json').read_text())['status']=='complete','unfinished run')
    raw_by_id={r['sample_id']:r for r in raw}
    image_checks=0;tool_calls=0;detector_calls=0;render_seconds=0.;dispatch_seconds=0.;geometry_checks=0
    dense=Counter();failures=Counter();statuses=Counter();missing=Counter()
    for r in packet:
        sid=r['sample_id'];s=selected[sid];v=cached[sid];tool=v['tool'];d=r['assistant_geometry_review']
        check(overlays[sid]['decision_sha256']==hashlib.sha256(json.dumps(d,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'stale reviewed overlay')
        check(sha256(overlays[sid]['image'])==overlays[sid]['image_sha256'],'changed reviewed overlay')
        check(r['human_review'] is None and r['group_approval'] is None and r['accepted'] is False and r['evidence_verified'] is False,'fabricated acceptance')
        check(r['destination']==('train' if s['split']=='train' else 'internal_eval'),'split migration')
        check(v['question']==r['question']==by_id[sid]['question'],'changed question')
        path=Path('data/mirrorqa_dedup_v1/images')/r['image']
        check(sha256(path)==s['sha256']==v['image_sha256']==raw_by_id[sid]['image_sha256'],'changed source image')
        with Image.open(path) as im:original=im.convert('RGB');pixels=original.tobytes();size=original.size
        check(set(v['views'])==set(VARIANTS),'incomplete representations')
        check(tool['is_gold'] is False and tool['evidence_verified'] is False,'gold tool provenance')
        check(not {'body_identity','semantic_answer','human_review','reviewed_geometry','sample_id','image'}.intersection(tool),'review or ID in tool record')
        check(tool['tool_calls']==len(tool['calls']),'incorrect call count')
        check(v['dispatch_seconds']>=0 and all(c['seconds']>=0 for c in tool['calls']),'negative cost')
        dispatch_seconds+=v['dispatch_seconds'];tool_calls+=tool['tool_calls'];detector_calls+=sum(c['tool']=='detect_box' for c in tool['calls'])
        dense[sum(p['available'] for p in tool['dense_points'])]+=1;statuses[tool['status']]+=1;failures[str(tool['failure_kind'])]+=1
        for variant,meta in v['views'].items():
            check(sha256(meta['image'])==meta['image_sha256'],'modified cached view')
            with Image.open(meta['image']) as im:
                check(im.size==size,'changed dimensions')
                if variant in ('C0','T') or meta['fallback']:check(im.convert('RGB').tobytes()==pixels,'incorrect original fallback')
            check(r['question'] in meta['prompt'],'missing original question')
            check(meta['render_seconds']>=0,'negative render cost');render_seconds+=meta['render_seconds'];image_checks+=1
            if tool['status']!='ok':check(meta['fallback']==(variant!='C0') and not meta['coordinates'] and not meta['point_positions'] and not meta['edges'],'fabricated failed observation')
        vv=v['views'];check(vv['T']['coordinates']==vv['VT']['coordinates'],'T VT mismatch')
        check(vv['V2']['point_positions']==vv['VT']['point_positions'],'V2 VT mismatch')
        check(vv['V3']['point_positions']==vv['V4']['point_positions'],'V3 V4 mismatch')
        check(all(p in vv['V3']['point_positions'] for p in vv['V2']['point_positions']),'V2 not contained')
        check(all(p in vv['V4']['point_positions'] for e in vv['V4']['edges'] for p in e),'missing edge endpoint')
        if d['status']=='verified':
            g=r['reviewed_geometry'];o=g['owner_box'];t=g['target_box'];cx=(t[0]+t[2])/2;cy=(t[1]+t[3])/2
            check(o[0]<=cx<=o[2] and o[1]<=cy<=o[3],'target center outside owner '+str(d['index']))
            for key,p in g['keypoints'].items():
                check(p['available']==(p['position'] is not None),'availability mismatch')
                if not p['available']:missing[key]+=1
            anchors=[g['keypoints'][k]['position'] for k in g['anchor_keys']]
            if all(a is not None for a in anchors):
                delta=cx-sum(a[0] for a in anchors)/2;tolerance=max(2,.02*(o[2]-o[0]));answer='unknown' if abs(delta)<=tolerance else 'right' if delta>0 else 'left'
                check(labels[sid]['screen_answer']==answer,'screen derivation mismatch')
                check(r['valid_pending_pair']==(answer!='unknown'),'incorrect valid status')
            else:check(not r['valid_pending_pair'],'missing reference accepted')
            check(labels[sid]['body_answer']==d['identity'],'body mismatch');geometry_checks+=1
        if r['valid_pending_pair']:check(sid in labels and labels[sid]['valid_pending_pair'] is True,'valid source lacks pair')
    valid=[r for r in packet if r['valid_pending_pair']]
    plan=make_plan([r['sample_id'] for r in valid]);write_json(ROOT/'delivery_spotcheck_plan.json',plan)
    write_jsonl(ROOT/'delivery_pending_pairs.jsonl',[dict(sample_id=r['sample_id'],destination=r['destination'],source_group=r['source_group'],part=r['part'],annotation_packet=str(ROOT/'pending_packet.jsonl'),supervision_file=str(ROOT/'supervision.jsonl'),human_review=None,group_approval=None,accepted=False,evidence_verified=False) for r in valid])
    result=dict(status='passed',scope='Engineering consistency and provenance; visual correctness remains assisted pending human sampling',sources=len(packet),valid_pending=len(valid),strata=exhaustion,old_pairs=dict(Counter(r['split'] for r in old)),old_train_sources=len({r['pair_id'] for r in old if r['split']=='train'}),image_checks=image_checks,geometry_checks=geometry_checks,
        automatic_tool_status=dict(statuses),automatic_failure_kinds=dict(failures),automatic_dense_counts=dict(dense),actual_tool_calls=tool_calls,actual_detector_calls=detector_calls,dispatch_seconds=dispatch_seconds,render_seconds=render_seconds,reviewed_missing_points=dict(missing),preannotation_seconds=sum(r['seconds'] for r in raw),human_receipts=0,accepted_new=0,evidence_verified=False)
    write_json(ART/'candidate_audit.json',result)
    paths=[ROOT/'pending_packet.jsonl',ROOT/'supervision.jsonl',ROOT/'review_summary.json',ROOT/'assistant_review.jsonl',ROOT/'assistant_geometry_review.jsonl',ROOT/'assistant_final_audit.jsonl',ROOT/'delivery_pending_pairs.jsonl',ROOT/'delivery_spotcheck_plan.json',ART/'candidate_views.jsonl',ART/'candidate_audit.json',ART/'smoke_raw.jsonl',ART/'smoke_audit.json',ART/'reviewed_images.json']
    write_json(ROOT/'delivery_manifest.json',dict(status='automatic_preparation_complete_pending_human_sampling',host=socket.gethostname(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),candidate_seed=20260920,spotcheck_seed=20261005,summary=result,artifacts={str(p):sha256(p) for p in paths},preserved_inputs=frozen['preserved_inputs'],human_review=None,group_approval=None,accepted=False,evidence_verified=False,storage=dict(tracked='Compact packets, raw, protocols, review decisions, pages, metrics and indexes',regenerable_nas='Tool PNGs and review sheets at artifacts/tool_views/visual_assistance_prep_v1',transfer_required_nas='Existing adapter and complete runs remain at resource_map paths; no weights uploaded'),training_ready=False,blockers=['No human sampling receipts','Original English questions unsupported by unchanged v3 query adapter','Internal evaluation lower-limb queue exhausted below target']))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
