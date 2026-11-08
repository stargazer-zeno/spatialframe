"""Merge reviewed v2/v3 source relations without rewriting historical isolation.

Usage: PYTHONPATH=src python scripts/annotation/merge_pipeline_1k_sources.py
Inputs: frozen download order, old components, signed labels and reviewed links.
Output: versioned source isolation and eligible representatives, never model data.
"""
from collections import defaultdict
import json
from pathlib import Path
from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.pipeline_1k import passed_review_groups

BASE = Path('data/annotations')
ART = Path('artifacts/pipeline_1k_v1')


def merge_groups(downloads, previous, links, decisions, existing):
    """Retain old component IDs and choose earliest valid label, regardless of side."""
    parent = {s:s for s in downloads}
    def find(s):
        if s not in parent: raise ValueError('unknown linked source: '+s)
        while parent[s] != s:
            parent[s] = parent[parent[s]]; s = parent[s]
        return s
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[b]=a
    for group in previous:
        for s in group['members']: join(group['members'][0],s)
    for a,b in links: join(a,b)
    parts=defaultdict(list)
    for s in downloads: parts[find(s)].append(s)
    old_ids={s:g['source_group'] for g in previous for s in g['members']}
    groups=[]
    for members in parts.values():
        members.sort(key=lambda s:downloads[s]['candidate_rank'])
        valid=[s for s in members if decisions.get(s,{}).get('status')=='verified']
        accepted=set(members)&set(existing)
        if len(accepted)>1: raise ValueError('multiple existing representatives in merged component')
        representative=valid[0] if valid else None
        if accepted and representative not in accepted: raise ValueError('frozen ordering would replace accepted representative')
        source=next((old_ids[s] for s in members if s in old_ids),members[0])
        groups.append(dict(source_group=source,members=members,retained_label_valid_source=representative,
                           other_label_valid_reserves=valid[1:],label_review_required=not valid,
                           policy='one label-valid representative per related-source component; frozen rank priority'))
    return sorted(groups,key=lambda g:downloads[g['members'][0]]['candidate_rank'])


def main():
    previous_path=BASE/'pipeline_1k_sources_v2/source_isolation_v1.json'
    previous=json.loads(previous_path.read_text())
    inputs=[BASE/'pipeline_1k_sources_v1/frozen_candidates.jsonl',previous_path,ART/'remaining_duplicates_reviews.jsonl',ART/'remaining_source_relations/source_adjudications.jsonl']
    for path,expected in [(Path(previous['adjudication_path']),previous['adjudication_sha256']),
                          (ART/'external_duplicates_adjudication_v1.jsonl',previous['retrieval_adjudication_sha256']),
                          (BASE/'pipeline_1k_sources_v2/downloads.jsonl',previous['downloads_sha256'])]:
        if sha256(path)!=expected:raise ValueError('old evidence changed')
        inputs.append(path)
    downloads={};decisions={};passed=set()
    for version in ('v2','v3'):
        root=BASE/('pipeline_1k_sources_'+version);path=root/'downloads.jsonl';inputs.append(path)
        for r in read_jsonl(path):
            if r['status']!='downloaded':continue
            if r['sample_id'] in downloads:raise ValueError('duplicate downloaded source')
            downloads[r['sample_id']]=r
        for batch in sorted(root.glob('review_batch*')):
            ds=read_jsonl(batch/'assistant_reviews.jsonl');byid={r['sample_id']:r for r in ds}
            if len(byid)!=len(ds) or set(byid)&set(decisions):raise ValueError('duplicate label')
            checks={r['sample_id']:r for r in read_jsonl(batch/'spotcheck_receipts.jsonl')}
            plan=json.loads((batch/'spotcheck_plan.json').read_text())
            passed.update(passed_review_groups(plan['groups'],checks,byid,allow_assistant_errors=True))
            decisions.update(byid)
            inputs.extend(batch/name for name in ('assistant_reviews.jsonl','spotcheck_receipts.jsonl','spotcheck_plan.json'))
    if len({r['candidate_rank'] for r in downloads.values()})!=len(downloads):raise ValueError('nonunique frozen ranks')
    links=[]
    for r in read_jsonl(ART/'remaining_duplicates_reviews.jsonl'):
        if r['disposition']!='related_source_conservative_group':continue
        if not r['actually_viewed'] or sha256(r['review_image'])!=r['review_image_sha256']:raise ValueError('unviewed/changed relation')
        links.append((r['a'],r['b']))
    for r in read_jsonl(ART/'remaining_source_relations/source_adjudications.jsonl'):
        if r['status']!='related_source_component_link' or not r['actually_viewed']:raise ValueError('unresolved source link')
        if sha256(r['review_image'])!=r['review_image_sha256']:raise ValueError('source review image changed')
        links.append((r['sample_id'],r['reference_id']))
    formal_path=BASE/'pipeline_1k_v1/inputs.jsonl';formal=read_jsonl(formal_path)
    existing={r['pair_id'] for r in formal}&set(downloads)
    if any(r['split']!='train' for r in formal if r['pair_id'] in downloads):raise ValueError('external evaluation conflict')
    groups=merge_groups(downloads,previous['groups'],links,decisions,existing)
    aliases={s:g['source_group'] for g in groups for s in g['members']}
    eligible=[g['retained_label_valid_source'] for g in groups if g['retained_label_valid_source']]
    if not set(eligible)<=passed:raise ValueError('unresolved group review')
    cohorts=[]
    for c in previous['cohorts']:
        active={aliases[s] for s in c['members']}
        members={s for s in downloads if aliases[s] in active}
        # Reviewed concert audience image is a distinct person/component at the same dated event.
        if c['cohort_id']=='cohort_bitola':members.add('commons_198637774')
        cohorts.append(dict(c,members=sorted(members,key=lambda s:downloads[s]['candidate_rank'])))
    cohort_ids={s:c['cohort_id'] for c in cohorts for s in c['members']}
    result=dict(version='external_source_isolation_v2',status='source_graph_reviewed_compilation_pending',groups=groups,
                source_groups=aliases,cohorts=cohorts,cohort_ids=cohort_ids,eligible_label_valid_ids=eligible,
                related_label_valid_reserves=[s for g in groups for s in g['other_label_valid_reserves']],
                inputs={str(p):sha256(p) for p in sorted(set(inputs))},formal_inputs_at_merge_sha256=sha256(formal_path),
                existing_sources_preserved=sorted(existing),human_review=None,evidence_verified=False,
                limitations='Reviewed metadata/component grouping and approximate retrieval, not proof of exhaustive independence; all new cohorts training-only.')
    out=BASE/'pipeline_1k_sources_v3/source_isolation_v2.json'
    if out.exists() and json.loads(out.read_text())!=result:raise ValueError('refuse overwriting a different source graph')
    write_json(out,result)
    print(json.dumps(dict(downloaded=len(downloads),reviewed=len(decisions),valid=sum(d['status']=='verified' for d in decisions.values()),eligible=len(eligible),reserves=len(result['related_label_valid_reserves']),existing=len(existing),new_eligible=[s for s in eligible if s not in existing])))

if __name__=='__main__':main()
