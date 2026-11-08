"""Independently audit completed dataset counts, geometry and provenance, read-only.

Usage: PYTHONPATH=src python scripts/annotation/audit_pipeline_1k_delivery_data.py --out JSON
Reads current formal inputs/supervision/geometry/exposure and versioned source
graphs. Writes a separate diagnostic; does not alter data or running tool inputs.
This audit does not claim all tool observations or visual semantic re-review.
"""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
from PIL import Image
from mirrorframe.io import read_jsonl,sha256,write_json
from mirrorframe.geometry import box_valid,screen_relation
from mirrorframe.visual_questions import question_key
from mirrorframe.pipeline_1k import passed_review_groups,sha256_receipt

ROOT=Path('data/annotations/pipeline_1k_v1')

def audit():
    errors=[];bindings={}
    legacy_path=Path('data/annotations/visual_assistance_prep_v1/supervision.jsonl')
    legacy={r['sample_id']:r for r in read_jsonl(legacy_path)};bindings[str(legacy_path)]=sha256(legacy_path)
    historical_absent=[]
    def read(name):
        p=ROOT/(name+'.jsonl');bindings[str(p)]=sha256(p);return read_jsonl(p)
    candidates={r['sample_id']:r for r in read('candidates')}
    rows=read('inputs');labels=read('supervision');geometry=read('review_geometry');exposure=read('exposure');resources=read('external_resources')
    labs={r['question_id']:r for r in labels};geos={r['pair_id']:r for r in geometry};exp={r['pair_id']:r for r in exposure}
    if len(labs)!=len(labels) or len(geos)!=len(geometry):errors.append('duplicate label/geometry identity')
    if len(set(r['question_id'] for r in rows))!=len(rows) or set(labs)!=set(r['question_id'] for r in rows):errors.append('question identity mismatch')
    allowed={'question_id','pair_id','source_group','image','image_sha256','question','frame','split','part','accepted','question_version','historical_split'}
    pairs=defaultdict(list);groups=defaultdict(set);hashes=defaultdict(set);strata=Counter();human=Counter();origins=Counter();dims={};body_screens=Counter()
    for r in rows:
        if set(r)-allowed:errors.append('unexpected input fields:'+r['question_id'])
        l=labs[r['question_id']]
        if not r['accepted'] or not l['accepted'] or l['evidence_verified'] is not False:errors.append('acceptance/provenance:'+r['question_id'])
        if r['question_version']!=l['question_version'] or question_key(r)!=r['question_version']:errors.append('question version:'+r['question_id'])
        pairs[r['pair_id']].append(r);groups[r['source_group']].add(r['split']);hashes[r['image_sha256']].add(r['pair_id']);origins[l['label_origin']]+=1
    for sid,pair in pairs.items():
        try:
            assert len(pair)==2 and {r['frame'] for r in pair}=={'body','screen'},'incomplete pair'
            a=pair[0];byframe={r['frame']:r for r in pair}
            assert all(all(r[k]==a[k] for k in ['pair_id','image','image_sha256','source_group','split','part']) for r in pair),'pair mismatch'
            if sid not in exp:
                assert sid in candidates,'untraceable source'
                historical_absent.append(sid)
            assert not(a['split']=='train' and exp.get(sid,{}).get('protected_evaluation',False)),'historical eval in train'
            assert sha256(a['image'])==a['image_sha256'],'image hash'
            with Image.open(a['image']) as im:im.load();w,h=im.size
            dims[sid]=[w,h];g=geos[sid]['geometry']
            assert geos[sid]['accepted'] and geos[sid]['evidence_verified'] is False,'geometry provenance'
            assert all(box_valid(g[k],w,h) for k in ['owner_box','target_box']),'box invalid'
            points_by_key={k:(v.get('position') if isinstance(v,dict) and v.get('available') else None) if isinstance(v,dict) else v for k,v in g['keypoints'].items()}
            for pt in points_by_key.values():
                assert pt is None or (len(pt)==2 and all(math.isfinite(v) for v in pt) and 0<=pt[0]<=w and 0<=pt[1]<=h),'keypoint bounds'
            body=labs[byframe['body']['question_id']]['semantic_answer'];screen=labs[byframe['screen']['question_id']]['semantic_answer']
            assert body==(g['body_identity'] if 'body_identity' in g else legacy[sid]['body_identity']) and body in ('left','right'),'body label mismatch'
            if 'body_identity' not in g:assert Path(geos[sid]['confirmation_file']).is_file(),'missing historical batch confirmation'
            family='shoulder' if a['part']=='upper' else 'hip'
            points=[points_by_key[s+'_'+family] for s in ['left','right']];assert all(x is not None for x in points),'missing frame anchor'
            anchor=[sum(x[k] for x in points)/2 for k in [0,1]]
            derived=screen_relation(g['target_box'],anchor,max(2,.02*(g['owner_box'][2]-g['owner_box'][0])))
            assert derived==screen and screen in ('left','right'),f'screen mismatch:{derived}/{screen}'
            strata[(a['split'],a['part'],body)]+=1;body_screens[(a['split'],body,screen)]+=1
            human['recorded_human' if geos[sid].get('human_review') else 'assistant_only']+=1
        except (AssertionError,KeyError,ValueError) as e:errors.append(sid+':'+str(e))
    for split,n in [('train',250),('dev',25),('final',50)]:
        for part in ['upper','lower']:
            for side in ['left','right']:
                if strata[(split,part,side)]!=n:errors.append('stratum:'+str((split,part,side,strata[(split,part,side)])))
    if any(len(s)>1 for s in groups.values()):errors.append('source_group crosses splits')
    if any(len(s)>1 for s in hashes.values()):errors.append('identical image bytes reused across sources')
    graph_path=Path('data/annotations/pipeline_1k_sources_v5/source_isolation_v4.json');graph=json.loads(graph_path.read_text());bindings[str(graph_path)]=sha256(graph_path)
    for p,expected in graph['inputs'].items():
        if sha256(p)!=expected:errors.append('source graph bound evidence changed:'+p)
    for g in graph['groups']:
        if len(set(g['members'])&pairs.keys())>1:errors.append('related component has multiple accepted representatives:'+g['source_group'])
    for c in graph['cohorts']:
        if any(pairs[s][0]['split']!='train' for s in c['members'] if s in pairs):errors.append('external cohort split:'+c['cohort_id'])
    isolation_path=ROOT/'source_isolation.json';isolation=json.loads(isolation_path.read_text());bindings[str(isolation_path)]=sha256(isolation_path)
    if set(isolation['excluded_ids'])&pairs.keys():errors.append('quarantined source accepted')
    for sid,alias in isolation['source_groups'].items():
        if sid in pairs and pairs[sid][0]['source_group']!=alias:errors.append('historical source alias mismatch:'+sid)
    review_roots=[ROOT]+sorted(Path('data/annotations').glob('pipeline_1k_sources_v*/review_batch*'))
    signed=set()
    for folder in review_roots:
        checks_path=folder/'spotcheck_receipts.jsonl';plan_path=folder/'spotcheck_plan.json';decision_path=folder/'assistant_reviews.jsonl'
        checks={r['sample_id']:r for r in read_jsonl(checks_path)};decisions={r['sample_id']:r for r in read_jsonl(decision_path)}
        plan=json.loads(plan_path.read_text());passed=passed_review_groups(plan['groups'],checks,decisions,allow_assistant_errors=True)
        for path in [checks_path,plan_path,decision_path]:bindings[str(path)]=sha256(path)
        for sid in set(decisions)&pairs.keys():
            if sid not in passed or sha256_receipt(decisions[sid])!=checks.get(sid,{}).get('decision_sha256'):errors.append('unresolved assistant receipt:'+sid)
            if geos[sid]['geometry']!=decisions[sid]:errors.append('formal geometry differs from signed review:'+sid)
            signed.add(sid)
    for r in resources:
        if sha256(r['metadata_path'])!=r['metadata_sha256']:errors.append('external metadata:'+r['pair_id'])
        if r['pair_id'] not in pairs:errors.append('external resource not accepted:'+r['pair_id'])
    return dict(status='passed' if not errors else 'needs_resolution',errors=errors,scope='Data-only structural/geometry/identity audit; prior visual reviews retained, live tool completion excluded',pairs=len(pairs),questions=len(rows),unique_pixel_hashes=len(hashes),strata={'/'.join(k):v for k,v in sorted(strata.items())},body_screen_distribution={'/'.join(k):v for k,v in sorted(body_screens.items())},review_provenance=dict(human),label_origins=dict(origins),external_resources=len(resources),signed_assistant_sources_checked=len(signed),historical_exposure_index_absent_count=len(historical_absent),historical_exposure_index_semantics='Sparse index of pre-expansion exposure; absence is not an independent-source claim; candidate records and actual label reviews retain provenance.',bindings=bindings,evidence_verified=False,independent_final=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);a=p.parse_args();result=audit();write_json(a.out,result);print(json.dumps({k:result[k] for k in ['status','errors','pairs','questions','strata','review_provenance','historical_exposure_index_absent_count']},ensure_ascii=False));raise SystemExit(bool(result['errors']))
