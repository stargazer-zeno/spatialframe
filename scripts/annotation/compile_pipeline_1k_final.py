"""Append reviewed v2/v3/v4/v5 sources using merged source isolation and preserve old allocations.

Usage: PYTHONPATH=src python scripts/annotation/compile_pipeline_1k_final.py
Reads source isolation, signed label receipts and actual downloaded images;
snapshots formal files, fills only training quotas, verifies and refreshes the
existing review page with real external paths. No model or tool is executed.
"""
from collections import Counter
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import socket
import tarfile

from PIL import Image
from mirrorframe.geometry import box_valid, screen_relation
from mirrorframe.io import read_jsonl, write_json, write_jsonl, sha256
from mirrorframe.pipeline_1k import ROOT, TARGET, passed_review_groups, sha256_receipt, training_strata, verify, report
from mirrorframe.visual_questions import question_key

EXTERNALS = [Path('data/annotations/pipeline_1k_sources_'+v) for v in ('v2','v3','v4','v5')]
ART = Path('artifacts/pipeline_1k_v1')


def validate_label(d, image):
    """Reject provenance, image and geometry mismatches before writing formal data."""
    if d['status'] != 'verified' or d['human_review'] is not None or d['evidence_verified'] is not False:
        raise ValueError('unverified or misattributed label')
    if sha256(d['review_image']) != d['review_image_sha256'] or sha256(image['path']) != d['image_sha256'] or image['sha256'] != d['image_sha256']:
        raise ValueError('image evidence changed')
    with Image.open(image['path']) as im:
        im.load()
        if im.size != (image['width'], image['height']): raise ValueError('dimensions changed')
    w,h=image['width'],image['height']
    if not all(box_valid(d[k],w,h) for k in ('owner_box','target_box')): raise ValueError('invalid box')
    for point in d['keypoints'].values():
        if point is not None and (len(point)!=2 or not all(math.isfinite(x) for x in point) or not (0<=point[0]<=w and 0<=point[1]<=h)):
            raise ValueError('invalid keypoint')
    anchors=[d['keypoints'].get(k+'_shoulder') for k in ('left','right')]
    if any(a is None for a in anchors): raise ValueError('missing shoulder')
    anchor=[sum(a[k] for a in anchors)/2 for k in (0,1)]
    screen=screen_relation(d['target_box'],anchor,max(2,.02*(d['owner_box'][2]-d['owner_box'][0])))
    if screen not in ('left','right') or screen!=d['screen_identity'] or d['body_identity'] not in ('left','right'):
        raise ValueError('unresolved or inconsistent side')
    if set(d['pair_questions']) != {'body','screen'}: raise ValueError('incomplete pair')
    return screen


def choose_sources(eligible, downloads, decisions, existing, counts):
    """Choose by frozen rank within remaining quotas; never by model/tool success."""
    selected=[]; counts=Counter(counts)
    for sid in sorted(eligible,key=lambda s:downloads[s]['candidate_rank']):
        if sid in existing: continue
        side=decisions[sid]['body_identity']; key='upper/'+side
        if counts[key]<250: selected.append(sid);counts[key]+=1
    return selected


def main():
    iso_path=EXTERNALS[3]/'source_isolation_v4.json';iso=json.loads(iso_path.read_text())
    for path,expected in iso['inputs'].items():
        if sha256(path)!=expected:raise ValueError('bound source/label evidence changed: '+path)
    auth=json.loads((ROOT/'review_authorization.json').read_text())
    if auth.get('human_review_fabrication_prohibited') is not True or 'assistant' not in auth.get('expanded_group_reviewer_kinds',[]):
        raise ValueError('missing actual assistant group review authorization')
    decisions={};passed=set();review_paths={}
    for batch in sorted(b for root in EXTERNALS for b in root.glob('review_batch*')):
        ds=read_jsonl(batch/'assistant_reviews.jsonl');byid={r['sample_id']:r for r in ds}
        if len(byid)!=len(ds) or set(byid)&set(decisions):raise ValueError('duplicate label receipt')
        checks={r['sample_id']:r for r in read_jsonl(batch/'spotcheck_receipts.jsonl')}
        plan=json.loads((batch/'spotcheck_plan.json').read_text())
        passed.update(passed_review_groups(plan['groups'],checks,byid,allow_assistant_errors=True))
        decisions.update(byid);review_paths.update({s:str(batch/'assistant_reviews.jsonl') for s in byid})
    downloads={};metadata_paths={}
    for root in EXTERNALS:
        for r in read_jsonl(root/'downloads.jsonl'):
            if r['status']!='downloaded':continue
            if r['sample_id'] in downloads:raise ValueError('duplicate external source')
            downloads[r['sample_id']]=r;metadata_paths[r['sample_id']]=root/(r['sample_id']+'_thumbnail_metadata.json')
    eligible=set(iso['eligible_label_valid_ids'])
    if not eligible<=passed:raise ValueError('unresolved review group')
    for sid in eligible:
        validate_label(decisions[sid],downloads[sid])
        d=decisions[sid]
        if 'corrected_overlay' in d and (not d.get('corrected_overlay_actually_viewed') or sha256(d['corrected_overlay'])!=d['corrected_overlay_sha256']):
            raise ValueError('corrected overlay changed/unviewed')
        if sha256(metadata_paths[sid])!=downloads[sid]['metadata_sha256']:
            raise ValueError('source metadata changed')
    rows=read_jsonl(ROOT/'inputs.jsonl');labels=read_jsonl(ROOT/'supervision.jsonl');lab={r['question_id']:r for r in labels}
    oldrows=list(rows);oldlabels=list(labels);existing={r['pair_id'] for r in rows}
    protected={r['pair_id'] for r in read_jsonl(ROOT/'exposure.jsonl') if r['protected_evaluation']}
    if eligible&protected:raise ValueError('historical evaluation in external candidates')
    selected=choose_sources(eligible,downloads,decisions,existing,training_strata(rows,lab))
    source_splits={r['source_group']:r['split'] for r in rows}
    for c in iso['cohorts']:
        if c['allowed_split']!='train' or any(r['pair_id'] in c['members'] and r['split']!='train' for r in rows):raise ValueError('cohort split conflict')
    for g in iso['groups']:
        if len(set(g['members'])&(existing|set(selected)))>1:raise ValueError('multiple related representatives')
    hashes={r['image_sha256'] for r in rows}
    for sid in selected:
        if downloads[sid]['sha256'] in hashes:raise ValueError('duplicate image content')
        hashes.add(downloads[sid]['sha256'])
        if source_splits.get(iso['source_groups'][sid],'train')!='train':raise ValueError('source split conflict')
    if not selected:
        print('No additional quota-fitting sources; existing allocations preserved.');return
    run=Path('artifacts/runs')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+socket.gethostname()+'_pipeline_1k_final_compile')
    run.mkdir(parents=True,exist_ok=False)
    (run/'source.py').write_bytes(Path(__file__).read_bytes())
    before={p.name:sha256(p) for p in ROOT.iterdir() if p.is_file()}
    archive=run/'previous_formal.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(ROOT.iterdir()):
            if p.is_file():tar.add(p,arcname=p.name)
    write_json(run/'snapshot.json',dict(archive=str(archive.resolve()),sha256=sha256(archive),files=before,source_sha256=sha256(__file__),isolation_sha256=sha256(iso_path)))
    geometry=read_jsonl(ROOT/'review_geometry.jsonl');alloc=read_jsonl(ROOT/'allocation.jsonl');exposure=read_jsonl(ROOT/'exposure.jsonl')
    resources=read_jsonl(ROOT/'external_resources.jsonl') if (ROOT/'external_resources.jsonl').exists() else []
    for sid in selected:
        d=decisions[sid];im=downloads[sid];relative=str(Path(im['path']).resolve().relative_to(Path.cwd().resolve()))
        for frame,answer in [('body',d['body_identity']),('screen',d['screen_identity'])]:
            r=dict(question_id=sid+'_'+frame,pair_id=sid,source_group=iso['source_groups'][sid],image=relative,image_sha256=im['sha256'],question=d['pair_questions'][frame],frame=frame,split='train',part='upper',accepted=True)
            r['question_version']=question_key(r);rows.append(r)
            labels.append(dict(question_id=r['question_id'],question_version=r['question_version'],semantic_answer=answer,accepted=True,label_origin=review_paths[sid],evidence_verified=False))
        geometry.append(dict(pair_id=sid,geometry=d,human_review=None,accepted=True,evidence_verified=False))
        alloc.append(dict(sample_id=sid,split='train',part='upper',identity=d['body_identity'],decision_sha256=sha256_receipt(d),source_isolation_sha256=sha256(iso_path)))
        exposure.append(dict(pair_id=sid,records=[review_paths[sid]+':assistant_annotation',str(iso_path)+':source_review'],protected_evaluation=False,trained=False))
        resources.append(dict(pair_id=sid,image=relative,image_sha256=im['sha256'],source_page=im['source_page'],metadata_path=str(metadata_paths[sid]),metadata_sha256=im['metadata_sha256'],review_path=review_paths[sid],decision_sha256=sha256_receipt(d),source_group=iso['source_groups'][sid],cohort=iso['cohort_ids'].get(sid),storage='NAS',evidence_verified=False))
    assert rows[:len(oldrows)]==oldrows and labels[:len(oldlabels)]==oldlabels
    for name,data in [('inputs',rows),('supervision',labels),('review_geometry',geometry),('allocation',alloc),('exposure',exposure),('external_resources',resources)]:write_jsonl(ROOT/(name+'.jsonl'),data)
    status=json.loads((ROOT/'status.json').read_text());status['accepted']=dict(Counter(r['split'] for r in rows if r['frame']=='body'));status['missing']={s:TARGET[s]-status['accepted'][s] for s in TARGET};status['accepted_train_strata']=training_strata(rows,{r['question_id']:r for r in labels});status['accepted_external_sources']=len(resources);status['status']='partially_accepted_external_sources_tools_pending';write_json(ROOT/'status.json',status)
    result=verify();report()
    # Reuse the existing review page while correcting its legacy image-root assumption.
    page=ROOT/'review.html';content=page.read_text()
    for r in resources:
        legacy=str((Path('data/mirrorqa_dedup_v1/images')/Path(r['image']).name).resolve())
        content=content.replace(html.escape(legacy),html.escape(str(Path(r['image']).resolve())))
    page.write_text(content)
    write_json(ROOT/'resource_index.json',dict(root=str(ROOT.resolve()),status=status,files={p.name:sha256(p) for p in ROOT.iterdir() if p.is_file() and p.name!='resource_index.json'}))
    result.update(run=str(run),snapshot_sha256=sha256(archive),added_ids=selected,old_rows_unchanged=True,old_supervision_unchanged=True,inputs_sha256=sha256(ROOT/'inputs.jsonl'),source_isolation_sha256=sha256(iso_path),inference_started=False)
    write_json(ART/'final_compile_audit.json',result)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
