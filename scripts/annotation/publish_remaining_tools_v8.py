"""Publish reviewed V8 fallback repairs while preserving every prior success.

Usage: PYTHONPATH=src python scripts/annotation/publish_remaining_tools_v8.py
--run RUN --review DIR --out DATASET. Requires actual assistant checks bound to
rendered views plus full-group checks for sampled accepted errors. No model calls.
"""
import argparse,json,gzip
from pathlib import Path
from collections import Counter
from mirrorframe.io import read_jsonl,write_jsonl,write_json,sha256


def publish(run,review,out):
    run=Path(run).resolve();review=Path(review).resolve();out=Path(out).resolve();assert not out.exists()
    c=json.loads((run/'config.json').read_text());assert c['scope']=='full' and c['queries']==271
    for p,h in c['bindings'].items():assert sha256(p)==h,p
    a=json.loads((review/'independent_audit.json').read_text());assert a['status']=='passed' and a['questions']==271
    packet=read_jsonl(run/'packet.jsonl');ds={r['question_id']:r for r in read_jsonl(run/'decisions.jsonl')};gg={r['question_id']:r for r in read_jsonl(run/'generated.jsonl')}
    for phase,name in [('report','decisions.jsonl'),('render','generated.jsonl'),('audit','audits.jsonl')]:
        status=json.loads((run/(phase+'_status.json')).read_text());assert status['status']=='complete' and sha256(run/name)==status['sha256']
    checks=read_jsonl(review/'assistant_checks.jsonl');cc={r['question_id']:r for r in checks};assert len(cc)==len(checks)
    groups=json.loads((run/'visual_check_plan.json').read_text())['groups'];required={g['sample'] for g in groups}
    for g in groups:
        if cc.get(g['sample'],{}).get('review_status')=='reject_wrong_target':required.update(g['members'])
    assert required<=cc.keys(),'Incomplete sample or full-group actual review'
    rejected=set()
    for q,r in cc.items():
        assert q in ds and r['view']['image_sha256']==gg[q]['view']['image_sha256'] and sha256(gg[q]['view']['image'])==r['view']['image_sha256']
        assert r['automatic_outcome']==ds[q]['outcome'] and r['human_review'] is None and r['evidence_verified'] is False
        assert r['review_status'] in ['checked_no_clear_target_error','checked_not_adopted','reject_wrong_target']
        if r['review_status']=='reject_wrong_target':assert ds[q]['outcome']=='api_passed';rejected.add(q)
    parent=Path(c['parent_manifest']);m=json.loads(parent.read_text());source=parent.parent/'observations.jsonl';assert sha256(source)==m['observations_sha256']
    rows=read_jsonl(source);result=[];preserved=0
    for r in rows:
        q=r['question_id']
        if q not in ds:assert r['observation']['status']=='ok';preserved+=1;result.append(r);continue
        assert r['observation']['status']!='ok';d=ds[q];g=gg[q]
        outcome='assistant_rejected_wrong_target' if q in rejected else d['outcome']
        ob=dict(status='ok',failure_kind=None,execution_mode='actual_v8_dino_rtmw_api_selected',tool=g['tool'],view=g['view'],quality_status='api_passed_with_sampled_assistant_qc',evidence_verified=False) if outcome=='api_passed' else dict(r['observation'],v8_recovery_failure=outcome)
        result.append(dict(r,observation=ob,v8_recovery=dict(run=str(run),outcome=outcome,human_review=None,evidence_verified=False)))
    assert preserved==2329 and len(result)==2600
    for field in ['inputs','supervision']:assert sha256(m[field])==m[field+'_sha256']
    outcomes={q:('assistant_rejected_wrong_target' if q in rejected else d['outcome']) for q,d in ds.items()};counts=Counter(outcomes.values());added=counts['api_passed'];assert sum(r['observation']['status']=='ok' for r in result)==2329+added
    out.mkdir(parents=True);write_jsonl(out/'observations.jsonl',result)
    manifest=dict(version='tool_recovery_v8_reviewed',status='complete',parent_manifest=str(parent),parent_manifest_sha256=sha256(parent),run=str(run),protocol_sha256=sha256(run/'config.json'),queries=2600,attempted=271,prior_success_preserved=2329,adopted_new_recoveries=added,tool_available=2329+added,remaining_unavailable=271-added,observations_sha256=sha256(out/'observations.jsonl'),inputs=m['inputs'],inputs_sha256=m['inputs_sha256'],supervision=m['supervision'],supervision_sha256=m['supervision_sha256'],visual_checks_sha256=sha256(review/'assistant_checks.jsonl'),evidence_verified=False,independent_final=False)
    write_json(out/'manifest.json',manifest);write_json(review/'publication.json',manifest)
    write_json(review/'final_counts.json',dict(outcomes=counts,added=added,remaining=271-added,withdrawn=sorted(rejected),by_split={s:dict(Counter(outcomes[r['question_id']] for r in packet if r['split']==s)) for s in ['train','dev','final']}))
    with gzip.open(review/'final_observations.jsonl.gz','wb') as f:f.write((out/'observations.jsonl').read_bytes())
    print(json.dumps(manifest,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--review',required=True);p.add_argument('--out',required=True);a=p.parse_args();publish(a.run,a.review,a.out)
