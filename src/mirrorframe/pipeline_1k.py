"""Versioned thousand-image inventory and annotation handoff, without training.

Usage: python -m mirrorframe.pipeline_1k prepare|verify|report|compile_reviews|tools_run.
Reads accepted revisions, historical evaluation inputs and source inventory;
writes separate model inputs/labels, candidate queues and honest pending status.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import random
import socket
import subprocess

from PIL import Image
from .io import read_jsonl, write_json, write_jsonl, sha256
from .annotation_sampling import make_plan

ROOT = Path('data/annotations/pipeline_1k_v1')
REV = Path('data/annotations/visual_questions_v2/revisions/user_confirmed_20261023')
SEED = 20260920
TARGET = {'train': 1000, 'dev': 100, 'final': 200}


def pair_id(row):
    return str(row.get('pair_id') or row.get('sample_id') or row.get('question_id') or '').removesuffix('_body').removesuffix('_screen')


def split_role(row, filename):
    """Any explicit evaluation role dominates an inherited train split."""
    value = str(row.get('split', '')) + ' ' + str(row.get('cohort', '')) + ' ' + filename
    return 'evaluation' if any(x in value.lower() for x in ('dev', 'eval', 'held', 'calibration', 'endpoint', 'validation')) else 'observed'


def eligible_reuse(rows, labels, protected):
    result=[];counts=Counter()
    for r in sorted(rows, key=lambda x:x['question_id']):
        if r['frame']!='body' or r['split'] not in ('old_train','new_train') or r['pair_id'] in protected:
            continue
        if not r['accepted'] or not labels[r['question_id']]['accepted']:
            continue
        key=r['part']+'/'+labels[r['question_id']]['semantic_answer']
        if key not in ('upper/left','upper/right','lower/left','lower/right'):
            raise ValueError('invalid accepted stratum')
        if counts[key]<250:result.append(r['pair_id']);counts[key]+=1
    return result


def prepare():
    if ROOT.exists():raise FileExistsError('preserve existing version; verify or continue its pending stages')
    rows=read_jsonl(REV/'inputs.jsonl');labels={r['question_id']:r for r in read_jsonl(REV/'supervision.jsonl')}
    geometries={r['pair_id']:r for r in read_jsonl(REV/'review_geometry.jsonl')}
    accepted_manifest=json.loads((REV/'manifest.json').read_text())
    for name,digest in accepted_manifest['artifacts'].items():
        if sha256(REV/name)!=digest:raise ValueError('accepted revision hash mismatch: '+name)
    audit=read_jsonl('artifacts/audit/manifest.jsonl');byid={r['sample_id']:r for r in audit}
    exposure=defaultdict(set);protected=set();source_files={}
    for r in rows:
        exposure[r['pair_id']].add(str(REV/'inputs.jsonl')+':'+r['split'])
        if r['split'] not in ('old_train','new_train'):protected.add(r['pair_id'])
    # Discover compact input records; do not scan giant runs or model answers.
    paths=set(Path('artifacts').glob('*/*.jsonl'))
    for base in [Path('data/annotations/visual_assistance_prep_v1'),Path('data/pilot_v1')]:
        paths.update(base.glob('*.jsonl'))
    for p in sorted(paths):
        # Inventory membership is not model/developer exposure.
        if p.parent.name == 'audit' or p.stem in ('queue', 'reserve_queue', 'excluded_at_freeze', 'image_fingerprints', 'manifest', 'exposure'):
            continue
        if p.stat().st_size>20_000_000:continue
        values=read_jsonl(p);used=False
        for r in values:
            sid=pair_id(r)
            if sid not in byid:continue
            exposure[sid].add(str(p)+':'+split_role(r,p.stem));used=True
            if split_role(r,p.stem)=='evaluation':protected.add(sid)
        if used:source_files[str(p)]=sha256(p)
    # Protect identities and their source groups, not just IDs.
    protected_groups={byid[s]['source_group'] for s in protected if s in byid}
    protected_hashes={byid[s]['sha256'] for s in protected if s in byid}
    protected|={r['sample_id'] for r in audit if r['source_group'] in protected_groups or r['sha256'] in protected_hashes}
    reused=eligible_reuse(rows,labels,protected);reuse_set=set(reused)
    selected=[dict(r,split='train',historical_split=r['split']) for r in rows if r['pair_id'] in reuse_set]
    reserve=read_jsonl('data/annotations/expansion_v1/reserve_queue.jsonl')
    edges=read_jsonl('data/annotations/expansion_v1/near_candidates.jsonl')
    quarantine={e[k] for e in edges for k in ('a','b')}
    seen_groups={byid[s]['source_group'] for s in exposure if s in byid}
    seen_hashes={byid[s]['sha256'] for s in exposure if s in byid}
    candidates=[];excluded=[];rng=random.Random(SEED)
    for part in ('human_upper_limb','human_lower_limb'):
        pool=sorted([r for r in reserve if r['part']==part],key=lambda r:r['sample_id']);rng.shuffle(pool)
        for r in pool:
            sid=r['sample_id']
            reason=('historically_exposed' if sid in exposure or r['source_group'] in seen_groups or r['sha256'] in seen_hashes else 'near_duplicate_quarantine' if sid in quarantine else None)
            if reason:excluded.append(dict(sample_id=sid,reason=reason));continue
            seen_groups.add(r['source_group']);seen_hashes.add(r['sha256'])
            candidates.append(dict(r,candidate_rank=len(candidates)+1,accepted=False,body_identity=None,destination='unassigned_until_verified_labels',evidence_verified=False))
    english={r['image']:r['question'] for r in read_jsonl('data/mirrorqa_dedup_v1/vqa_files/all.jsonl')}
    images=Path('data/mirrorqa_dedup_v1/images');verification=[]
    for r in [byid[s] for s in reused]+candidates:
        path=images/r['image'];digest=sha256(path)
        if digest!=r['sha256']:raise ValueError('image changed '+str(path))
        with Image.open(path) as im:
            im.load()
            if im.size!=(r['width'],r['height']):raise ValueError('dimensions changed')
        verification.append(dict(sample_id=r['sample_id'],image=str(path.resolve()),sha256=digest,width=r['width'],height=r['height']))
    ROOT.mkdir(parents=True)
    write_jsonl(ROOT/'inputs.jsonl',selected)
    write_jsonl(ROOT/'supervision.jsonl',[labels[r['question_id']] for r in selected])
    write_jsonl(ROOT/'review_geometry.jsonl',[geometries[s] for s in reused])
    write_jsonl(ROOT/'exposure.jsonl',[dict(pair_id=s,records=sorted(v),protected_evaluation=s in protected) for s,v in sorted(exposure.items())])
    write_jsonl(ROOT/'candidates.jsonl',candidates);write_jsonl(ROOT/'excluded.jsonl',excluded)
    blind=[dict(schema_version='1.0',sample_id=r['sample_id'],image=r['image'],question=english[r['image']],image_width=r['width'],image_height=r['height']) for r in candidates]
    write_jsonl(ROOT/'blind_packet.jsonl',blind);write_jsonl(ROOT/'image_verification.jsonl',verification)
    write_json(ROOT/'spotcheck_plan.json',make_plan([r['sample_id'] for r in candidates],seed=SEED))
    counts=Counter(r['part']+'/'+labels[r['question_id']]['semantic_answer'] for r in selected if r['frame']=='body')
    write_json(ROOT/'protocol.json',dict(version='pipeline_1k_v1',created_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),seed=SEED,targets=TARGET,per_stratum={'train':250,'dev':25,'final':50},accepted_revision=str(REV),accepted_manifest_sha256=sha256(REV/'manifest.json'),source_files=source_files,new_source_download_authorized=True,review_policy='assistant visual supervision; one real check per20, error expands group human review; no fabricated human checks',allocation='after verified labels: for each limb/side, first25 unexposed sources dev, next50 final, remaining fill train deficit in frozen order; original exposure retained',evidence_verified=False,independent_final=False,limitations='Unknown upstream event provenance; local source_group and perceptual quarantine are not proof of independent acquisition. New candidates are unlabelled, not accepted.'))
    write_json(ROOT/'status.json',dict(status='inventory_complete_annotation_pending',accepted={'train':len(reused),'dev':0,'final':0},accepted_train_strata=dict(counts),candidate_sources=len(candidates),missing={'train':1000-len(reused),'dev':100,'final':200},protected_source_ids=len(protected),exposed_source_ids=len(exposure),training_started=False,evidence_verified=False))
    report()


def validate_pair(pair):
    """Reject mismatched images/splits masquerading as a complete body/screen pair."""
    if len(pair)!=2 or {r['frame'] for r in pair}!={'body','screen'}:
        raise ValueError('invalid pair')
    for key in ('pair_id','source_group','image','image_sha256','split','part'):
        if pair[0][key]!=pair[1][key]:
            raise ValueError('paired input identity mismatch: '+key)


def training_strata(rows, labels):
    """Count current training sources using only their body-question labels."""
    return dict(Counter(r['part']+'/'+labels[r['question_id']]['semantic_answer']
                        for r in rows if r['split']=='train' and r['frame']=='body'))


def source_isolation():
    """Load explicit reviewed source exclusions; no predicted duplicates here."""
    path=ROOT/'source_isolation.json'
    if not path.exists():return set(),{}
    data=json.loads(path.read_text())
    return set(data['excluded_ids']),data['source_groups']


def reserve_existing_splits(candidates, decisions, passed, excluded, previous, counts):
    """Reserve retained source assignments before filling holes from the frozen queue."""
    assigned={}
    for c in candidates:
        sid=c['sample_id'];d=decisions.get(sid,{})
        if sid in excluded or sid not in passed or d.get('status')!='verified' or sid not in previous:continue
        dest=previous[sid];part='upper' if 'upper' in c['part'] else 'lower'
        key=(dest,part,d['body_identity']);counts[key]+=1
        if counts[key]>{'train':250,'dev':25,'final':50}[dest]:raise ValueError('retained split exceeds quota')
        assigned[sid]=dest
    return assigned


def verify():
    rows=read_jsonl(ROOT/'inputs.jsonl');labels=read_jsonl(ROOT/'supervision.jsonl');lab={r['question_id']:r for r in labels}
    if len(lab)!=len(labels) or len(rows)!=len(lab):raise ValueError('label identity mismatch')
    groups=defaultdict(list);sources=defaultdict(set);hashes=defaultdict(set)
    protected={r['pair_id'] for r in read_jsonl(ROOT/'exposure.jsonl') if r['protected_evaluation']}
    excluded,aliases=source_isolation()
    for r in rows:
        if r['pair_id'] in excluded:raise ValueError('quarantined source in formal inputs')
        if r['pair_id'] in aliases and r['source_group']!=aliases[r['pair_id']]:raise ValueError('source alias mismatch')
        if any(k in r for k in ['semantic_answer','body_identity','target_box','owner_box','paired_answer']):raise ValueError('input leakage')
        if r['question_id'] not in lab or not r['accepted'] or not lab[r['question_id']]['accepted']:raise ValueError('pending input')
        if r['split']=='train' and r['pair_id'] in protected:raise ValueError('evaluation leaked into train')
        groups[r['pair_id']].append(r);sources[r['source_group']].add(r['split']);hashes[r['image_sha256']].add(r['split'])
    for pair in groups.values():
        validate_pair(pair)
    if any(len(s)>1 for s in list(sources.values())+list(hashes.values())):raise ValueError('cross-split source')
    status=json.loads((ROOT/'status.json').read_text())
    actual_counts={split:sum(pair[0]['split']==split for pair in groups.values()) for split in TARGET}
    if actual_counts!=status['accepted']:raise ValueError('status counts disagree with actual pairs')
    if training_strata(rows,lab)!=status['accepted_train_strata']:raise ValueError('training strata disagree with actual body labels')
    result=dict(status='passed_for_actual_partial_assets',pairs=len(groups),questions=len(rows),accepted=actual_counts,target_complete=actual_counts==TARGET,missing={s:TARGET[s]-actual_counts[s] for s in TARGET},evidence_verified=False)
    observation_file=ROOT/'observations.jsonl'
    observed=read_jsonl(observation_file) if observation_file.exists() else []
    observations={r['question_id']:r for r in observed}
    if len(observations)!=len(observed):raise ValueError('duplicate observation ID')
    valid={r['question_id'] for r in rows if r['question_id'] in observations and all(observations[r['question_id']].get(k)==r.get(k) for k in ('question_version','image_sha256','question'))}
    result['tool_coverage']=dict(valid_questions=len(valid),missing_questions=len(rows)-len(valid),obsolete_records=len(set(observations)-set(lab)),complete=len(valid)==len(rows))
    write_json(ROOT/'verification.json',result);print(json.dumps(result));return result


def report():
    status=json.loads((ROOT/'status.json').read_text());packet=read_jsonl(ROOT/'blind_packet.jsonl')
    cards=[]
    isolated,_=source_isolation()
    accepted_ids={r['pair_id'] for r in read_jsonl(ROOT/'inputs.jsonl')}
    review_file=ROOT/'assistant_reviews.jsonl'
    decisions={r['sample_id']:r for r in read_jsonl(review_file)} if review_file.exists() else {}
    labels={r['question_id']:r for r in read_jsonl(ROOT/'supervision.jsonl')}
    inputs=read_jsonl(ROOT/'inputs.jsonl');paired=defaultdict(list)
    for row in inputs:paired[row['pair_id']].append(row)
    obs_file=ROOT/'observations.jsonl'
    observations={r['question_id']:r['observation'] for r in read_jsonl(obs_file)} if obs_file.exists() else {}
    for r in inputs:
        if r['frame']!='body':continue
        path=(Path('data/mirrorqa_dedup_v1/images')/Path(r['image']).name).resolve()
        details=[]
        for q in paired[r['pair_id']]:
            label=labels[q['question_id']];observation=observations.get(q['question_id'],{})
            view=observation.get('view_path') or observation.get('view',{}).get('image')
            view_html='<img loading="lazy" width="400" src="'+html.escape(str(Path(view).resolve()))+'">' if view else ''
            details.append('<details><summary>'+html.escape(q['frame']+': '+q['question'])+'</summary><p>标签：'+html.escape(label['semantic_answer'])+'；来源：'+html.escape(label.get('label_origin','historical_accepted'))+'</p><p>V3：'+html.escape(str(observation.get('status','未运行')))+'；执行：'+html.escape(str(observation.get('execution_mode','未运行')))+'；失败原因：'+html.escape(str(observation.get('failure_kind')))+'；evidence_verified=false</p>'+view_html+'</details>')
        cards.append('<article data-state="accepted"><h3>'+html.escape(r['pair_id'])+' / '+html.escape(r['split'])+'</h3><img loading="lazy" width="400" src="'+html.escape(str(path))+'">'+''.join(details)+'</article>')
    for r in packet:
        if r['sample_id'] in accepted_ids:continue
        decision=decisions.get(r['sample_id'],{})
        state='excluded' if decision.get('status')=='excluded' else 'reviewed' if decision.get('status')=='verified' else 'pending'
        note=decision.get('reason','已视觉核验但尚未接收' if state=='reviewed' else '待预标注与审核；不是已接受标签')
        if r['sample_id'] in isolated:
            state='excluded';note='来源关联隔离；标签审核历史保留，见source_isolation.json'
        path=(Path('data/mirrorqa_dedup_v1/images')/r['image']).resolve()
        cards.append('<article data-state="'+state+'"><h3>'+html.escape(r['sample_id'])+'</h3><p>'+html.escape(r['question'])+'</p><img loading="lazy" width="400" src="'+html.escape(str(path))+'"><p>'+html.escape(note)+'</p></article>')
    (ROOT/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>千图扩充候选</title><h1>千图数据：已接收、逐题观察与待审核</h1><select id=filter><option value=all>全部</option><option value=accepted>已接收</option><option value=pending>待审核</option><option value=excluded>已排除</option><option value=reviewed>已核验未接收</option></select>'+''.join(cards)+'<script>document.querySelector("select").onchange=e=>document.querySelectorAll("article").forEach(a=>a.hidden=e.target.value!=="all"&&a.dataset.state!==e.target.value)</script>')
    write_json(ROOT/'resource_index.json',dict(root=str(ROOT.resolve()),status=status,files={p.name:sha256(p) for p in ROOT.iterdir() if p.is_file() and p.name!='resource_index.json'}))
    print(json.dumps(status,ensure_ascii=False))


def tools_run():
    """Reuse exact historical observations; execute new accepted questions only."""
    from .pipeline_resources import read_protocol, Replay
    from .visual_assistance import DenseLocator, render
    import time
    protocol=read_protocol();replay=Replay(protocol);mapping=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    rows=read_jsonl(ROOT/'inputs.jsonl');path=ROOT/'observations.jsonl'
    existing={r['question_id']:r for r in read_jsonl(path)} if path.exists() else {}
    run=Path('artifacts/runs')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+socket.gethostname()+'_pipeline_1k_v3')
    run.mkdir(parents=True,exist_ok=False)
    if path.exists():(run/'previous_observations.jsonl').write_bytes(path.read_bytes())
    write_json(run/'config.json',dict(inputs_sha256=sha256(ROOT/'inputs.jsonl'),backend=protocol['backend'],source_sha256=sha256(__file__),host=socket.gethostname(),previous_records=len(existing)))
    locator=None;records=[]
    for r in rows:
        original=(Path('data/mirrorqa_dedup_v1/images')/Path(r['image']).name).resolve()
        if sha256(original)!=r['image_sha256']:raise ValueError('input image changed')
        previous=existing.get(r['question_id'])
        if previous is not None:
            if any(previous[k]!=r[k] for k in ('question_version','image_sha256','question')):raise ValueError('prior observation input changed')
            records.append(previous);continue
        value=replay(str(original),r['question'])
        if value['failure_kind']=='cache_miss':
            if locator is None:locator=DenseLocator(mapping['grounding'],mapping['pose']['path'])
            tick=time.perf_counter()
            with Image.open(original) as im:
                im=im.convert('RGB');raw=locator(im,r['question']);view=render(im,raw,'V3',Path('artifacts/tool_views/pipeline_1k_v1')/(r['question_id']+'.png'))
            value=dict(execution_mode='actual',tool=raw,view=view,current_backend_seconds=time.perf_counter()-tick,cache_hits=0,failure_kind=raw.get('failure_kind'),status=raw['status'])
        records.append(dict(question_id=r['question_id'],question_version=r['question_version'],image_sha256=r['image_sha256'],question=r['question'],observation=value,evidence_verified=False))
        if len(records)%40==0:print('tools',len(records),len(rows),flush=True)
    write_jsonl(run/'observations.jsonl',records)
    write_jsonl(path,records)
    write_json(ROOT/'tool_verification.json',dict(status='complete_for_current_accepted_subset',questions=len(records),inputs_sha256=sha256(ROOT/'inputs.jsonl'),modes=dict(Counter(r['observation']['execution_mode'] for r in records)),statuses=dict(Counter(r['observation']['status'] for r in records)),backend=protocol['backend'],records_sha256=sha256(path),run=str(run.resolve()),evidence_verified=False))
    verify();report()


def passed_review_groups(groups,checks,byid,known_errors=(),allow_assistant_errors=False):
    """Require whole-group resolution; assistant review needs scoped authorization."""
    passed=set()
    for g in groups:
        expanded=any(s in known_errors or checks.get(s,{}).get('significant_error',False) for s in g['members'])
        required=g['members'] if expanded else [g['sampled_id']]
        good=True
        for sid in required:
            c=checks.get(sid,{})
            if not c.get('resolved') or c.get('reviewer_kind') not in ('assistant','human') or not c.get('reviewer_id'):good=False;break
            if expanded and c.get('reviewer_kind')!='human' and not allow_assistant_errors:good=False;break
            if c.get('decision_sha256')!=sha256_receipt(byid.get(sid,{})):good=False;break
        if good:passed.update(g['members'])
    return passed


def compile_reviews():
    """Compile explicit image-grounded review receipts; never infer review flags."""
    from .geometry import box_valid, screen_relation
    from .visual_questions import question_key
    receipts=ROOT/'assistant_reviews.jsonl'
    if not receipts.exists():raise FileNotFoundError('actual visual review receipts required; predictions alone are not accepted labels')
    decisions=read_jsonl(receipts);byid={r['sample_id']:r for r in decisions}
    if len(byid)!=len(decisions):raise ValueError('duplicate review receipt')
    candidates=read_jsonl(ROOT/'candidates.jsonl');candidate_ids={r['sample_id'] for r in candidates}
    if set(byid)-candidate_ids:raise ValueError('unknown review ID')
    checks_path=ROOT/'spotcheck_receipts.jsonl'
    checks={r['sample_id']:r for r in read_jsonl(checks_path)} if checks_path.exists() else {}
    groups=json.loads((ROOT/'spotcheck_plan.json').read_text())['groups']
    requirements=ROOT/'group_review_requirements.json'
    known_errors={sid for r in json.loads(requirements.read_text()) for sid in r['error_ids']} if requirements.exists() else set()
    authorization=ROOT/'review_authorization.json'
    auth=json.loads(authorization.read_text()) if authorization.exists() else {}
    allow_assistant_errors=auth.get('version')=='pipeline_1k_assistant_error_group_review_v1' and auth.get('scope')=='pipeline_1k_v1 only' and 'assistant' in auth.get('expanded_group_reviewer_kinds',[]) and auth.get('human_review_fabrication_prohibited') is True
    passed=passed_review_groups(groups,checks,byid,known_errors,allow_assistant_errors)
    original=read_jsonl(REV/'inputs.jsonl');oldlabs={r['question_id']:r for r in read_jsonl(REV/'supervision.jsonl')}
    protected={r['pair_id'] for r in read_jsonl(ROOT/'exposure.jsonl') if r['protected_evaluation']}
    isolated,aliases=source_isolation()
    reuse=set(eligible_reuse(original,oldlabs,protected|isolated))
    rows=[dict(r,split='train',historical_split=r['split']) for r in original if r['pair_id'] in reuse]
    labels=[oldlabs[r['question_id']] for r in rows];geo=[r for r in read_jsonl(REV/'review_geometry.jsonl') if r['pair_id'] in reuse]
    counts=Counter(('train',r['part'],oldlabs[r['question_id']]['semantic_answer']) for r in rows if r['frame']=='body')
    previous={r['pair_id']:r['split'] for r in read_jsonl(ROOT/'inputs.jsonl')} if (ROOT/'inputs.jsonl').exists() else {}
    assigned=reserve_existing_splits(candidates,byid,passed,isolated,previous,counts)
    allocations=[]
    for candidate in candidates:
        sid=candidate['sample_id'];d=byid.get(sid)
        if not d or d.get('status')!='verified' or sid not in passed or sid in isolated:continue
        if d.get('human_review') is not None:raise ValueError('assistant receipt cannot invent human review; use actual spotcheck receipts')
        if sha256(d['review_image'])!=d['review_image_sha256']:raise ValueError('changed review image')
        if d['image_sha256']!=candidate['sha256']:raise ValueError('wrong original image')
        w,h=candidate['width'],candidate['height']
        if not all(box_valid(d[k],w,h) for k in ('owner_box','target_box')):raise ValueError('invalid reviewed boxes')
        side=d['body_identity'];part='upper' if 'upper' in candidate['part'] else 'lower'
        if side not in ('left','right'):raise ValueError('unresolved body identity')
        family='shoulder' if part=='upper' else 'hip';points=d['keypoints']
        import math
        for point in points.values():
            if point is not None and (len(point)!=2 or not all(math.isfinite(v) for v in point) or not (0<=point[0]<=w and 0<=point[1]<=h)):
                raise ValueError('invalid reviewed keypoint')
        anchors=[points.get(k+'_'+family) for k in ('left','right')]
        if any(a is None for a in anchors):raise ValueError('missing anchor')
        anchor=[sum(a[k] for a in anchors)/2 for k in (0,1)]
        screen=screen_relation(d['target_box'],anchor,max(2,.02*(d['owner_box'][2]-d['owner_box'][0])))
        if screen not in ('left','right'):raise ValueError('ambiguous screen label')
        dest=assigned.get(sid) or next((split for split,quota in [('dev',25),('final',50),('train',250)] if counts[split,part,side]<quota),None)
        if dest is None:continue
        if set(d['pair_questions'])!={'body','screen'}:raise ValueError('paired questions required')
        for frame,answer in [('body',side),('screen',screen)]:
            row=dict(question_id=sid+'_'+frame,pair_id=sid,source_group=candidate['source_group'],image=str(Path('data/mirrorqa_dedup_v1/images')/candidate['image']),image_sha256=candidate['sha256'],question=d['pair_questions'][frame],frame=frame,split=dest,part=part,accepted=True)
            row['question_version']=question_key(row);rows.append(row)
            labels.append(dict(question_id=row['question_id'],question_version=row['question_version'],semantic_answer=answer,accepted=True,label_origin='assistant_visual_supervision_group_checked',evidence_verified=False))
        geo.append(dict(pair_id=sid,geometry=d,human_review=None,accepted=True,evidence_verified=False))
        if sid not in assigned:counts[dest,part,side]+=1
        allocations.append(dict(sample_id=sid,split=dest,part=part,identity=side,decision_sha256=sha256_receipt(d)))
    for row in rows:row['source_group']=aliases.get(row['pair_id'],row['source_group'])
    write_jsonl(ROOT/'inputs.jsonl',rows);write_jsonl(ROOT/'supervision.jsonl',labels);write_jsonl(ROOT/'review_geometry.jsonl',geo);write_jsonl(ROOT/'allocation.jsonl',allocations)
    status=json.loads((ROOT/'status.json').read_text());status.pop('compute_running',None);status['accepted']={s:sum(v for (split,part,side),v in counts.items() if split==s) for s in TARGET};status['missing']={s:TARGET[s]-status['accepted'][s] for s in TARGET};status['accepted_train_strata']=training_strata(rows,{r['question_id']:r for r in labels});status['accepted_new']=len(allocations);status['reviewed_candidate_sources']=len(byid);status['excluded_candidate_sources']=sum(r.get('status')=='excluded' for r in decisions);status['status']='labels_complete_tools_pending' if not any(status['missing'].values()) else 'partially_accepted_reviews_pending';write_json(ROOT/'status.json',status);verify();report()


def sha256_receipt(value):
    import hashlib
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','verify','report','tools_run','compile_reviews']);args=parser.parse_args();globals()[args.action]()

if __name__=='__main__':main()
