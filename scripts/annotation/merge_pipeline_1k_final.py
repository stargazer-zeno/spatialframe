"""Merge reviewed v2/v3/v4/v5 source relations without rewriting historical isolation.

Usage: PYTHONPATH=src python scripts/annotation/merge_pipeline_1k_final.py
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


from merge_pipeline_1k_sources import merge_groups


def merge_cohorts(downloads, aliases, previous, links):
    """Union split constraints without collapsing distinct source representatives."""
    sets=[(set(c['members']),{c['cohort_id']}) for c in previous]
    sets += [(set(pair),set()) for pair in links]
    expanded=[]
    for members, names in sets:
        active={aliases[s] for s in members}
        members={s for s in downloads if aliases[s] in active}
        changed=True
        while changed:
            changed=False
            for i,(other,ids) in enumerate(expanded):
                if members & other:
                    members |= other; names |= ids; expanded.pop(i);changed=True;break
        expanded.append((members,names))
    result=[]
    for members,names in expanded:
        if len(names)>1:raise ValueError('new link joins historical cohorts; explicit migration required')
        ordered=sorted(members,key=lambda s:downloads[s]['candidate_rank'])
        name=next(iter(names)) if names else 'cohort_topup_'+ordered[0]
        result.append(dict(cohort_id=name,members=ordered,allowed_split='train'))
    return sorted(result,key=lambda c:downloads[c['members'][0]]['candidate_rank'])


def main():
    previous_path=BASE/'pipeline_1k_sources_v4/source_isolation_v3.json'
    previous=json.loads(previous_path.read_text())
    inputs=[previous_path,BASE/'pipeline_1k_sources_v5/frozen_candidates.jsonl',ART/'final_duplicates_reviews.jsonl',ART/'final_source_relations/source_adjudications.jsonl']
    for path,expected in previous['inputs'].items():
        if sha256(path)!=expected: raise ValueError('old evidence changed: '+path)
        inputs.append(Path(path))
    downloads={};decisions={};passed=set()
    for version in ('v2','v3','v4','v5'):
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
    links=[];cohort_links=[]
    for r in read_jsonl(ART/'final_duplicates_reviews.jsonl'):
        if not r['actually_viewed'] or sha256(r['review_image'])!=r['review_image_sha256']:raise ValueError('unviewed/changed relation')
        if r['disposition'] in ('related_source_conservative_group','confirmed_same_artwork_reproduction'):links.append((r['a'],r['b']))
        elif r['disposition']=='related_source_cohort_link':cohort_links.append((r['a'],r['b']))
        elif r['disposition']!='shared_card_template_not_duplicate':raise ValueError('unknown duplicate disposition')
    for name in ('source_adjudications.jsonl',):
        for r in read_jsonl(ART/'final_source_relations'/name):
            if not r['actually_viewed'] or sha256(r['review_image'])!=r['review_image_sha256']:raise ValueError('source review changed')
            if r['status']=='related_source_component_link':links.append((r['sample_id'],r['reference_id']))
            elif r['status']=='related_source_cohort_link':cohort_links.append((r['sample_id'],r['reference_id']))
            elif r['status']!='distinct_source_no_link':raise ValueError('unresolved source relation')
    formal_path=BASE/'pipeline_1k_v1/inputs.jsonl';formal=read_jsonl(formal_path)
    existing={r['pair_id'] for r in formal}&set(downloads)
    if any(r['split']!='train' for r in formal if r['pair_id'] in downloads):raise ValueError('external evaluation conflict')
    groups=merge_groups(downloads,previous['groups'],links,decisions,existing)
    aliases={s:g['source_group'] for g in groups for s in g['members']}
    eligible=[g['retained_label_valid_source'] for g in groups if g['retained_label_valid_source']]
    if not set(eligible)<=passed:raise ValueError('unresolved group review')
    cohorts=merge_cohorts(downloads,aliases,previous['cohorts'],cohort_links)
    cohort_ids={s:c['cohort_id'] for c in cohorts for s in c['members']}
    result=dict(version='external_source_isolation_v4',status='source_graph_reviewed_compilation_pending',groups=groups,
                source_groups=aliases,cohorts=cohorts,cohort_ids=cohort_ids,eligible_label_valid_ids=eligible,
                related_label_valid_reserves=[s for g in groups for s in g['other_label_valid_reserves']],
                inputs={str(p):sha256(p) for p in sorted(set(inputs))},formal_inputs_at_merge_sha256=sha256(formal_path),
                existing_sources_preserved=sorted(existing),human_review=None,evidence_verified=False,
                limitations='Reviewed metadata/component grouping and approximate retrieval, not proof of exhaustive independence; all new cohorts training-only.')
    out=BASE/'pipeline_1k_sources_v5/source_isolation_v4.json'
    if out.exists() and json.loads(out.read_text())!=result:raise ValueError('refuse overwriting a different source graph')
    write_json(out,result)
    print(json.dumps(dict(downloaded=len(downloads),reviewed=len(decisions),valid=sum(d['status']=='verified' for d in decisions.values()),eligible=len(eligible),reserves=len(result['related_label_valid_reserves']),existing=len(existing),new_eligible=[s for s in eligible if s not in existing])))

if __name__=='__main__':main()
