"""Apply reviewed source groups while preserving retained split assignments.

Usage: PYTHONPATH=src python scripts/annotation/compile_pipeline_1k_isolation.py
Reads explicit duplicate adjudications, exposure and accepted/verified IDs;
snapshots all old formal files, writes source_isolation.json and recompiles.
No labels, visual review decisions or historical records are rewritten.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import socket
import tarfile
from pathlib import Path

from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.pipeline_1k import ROOT, compile_reviews


def main():
    adjudications=Path('artifacts/pipeline_1k_v1/duplicates_adjudication_v1.jsonl')
    decisions=read_jsonl(adjudications)
    if len(decisions)!=64 or {d['edge_index'] for d in decisions}!=set(range(1,65)):
        raise ValueError('incomplete adjudication')
    edges=read_jsonl('artifacts/pipeline_1k_v1/duplicates_scan_edges.jsonl')
    for d,e in zip(decisions,edges):
        if any(d[k]!=e[k] for k in ['a','b','a_sha256','b_sha256']):raise ValueError('changed candidate evidence')
    current=read_jsonl(ROOT/'inputs.jsonl');splits={r['pair_id']:r['split'] for r in current}
    valid=set(splits)|{r['sample_id'] for r in read_jsonl(ROOT/'assistant_reviews.jsonl') if r['status']=='verified'}
    protected={r['pair_id'] for r in read_jsonl(ROOT/'exposure.jsonl') if r['protected_evaluation']}
    ranks={r['sample_id']:r['candidate_rank'] for r in read_jsonl(ROOT/'candidates.jsonl')}
    parent={}
    def find(x):
        parent.setdefault(x,x)
        if parent[x]!=x:parent[x]=find(parent[x])
        return parent[x]
    for d in decisions:
        if d['relation']=='related_source_conservative':parent[find(d['b'])]=find(d['a'])
    components=defaultdict(list)
    for sid in list(parent):components[find(sid)].append(sid)
    groups=[];excluded=set();aliases={}
    for members in sorted(components.values(),key=lambda x:sorted(x)):
        members=sorted(members); historical=set(members)&protected
        eligible=set(members)&valid
        retained=None if historical or not eligible else min(eligible,key=lambda sid:({'final':0,'dev':1,'train':2}.get(splits.get(sid),3),ranks.get(sid,10**9),sid))
        gid='related_'+hashlib.sha256('\n'.join(members).encode()).hexdigest()[:20]
        aliases.update({sid:gid for sid in members});excluded.update(set(members)-{retained})
        groups.append(dict(source_group=gid,members=members,retained=retained,historical_evaluation=sorted(historical),policy='exclude whole related component when linked to historical evaluation; otherwise keep one final/dev/train/reserve source, frozen rank tie break'))
    run=Path('artifacts/runs')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+socket.gethostname()+'_pipeline_1k_isolation')
    run.mkdir(parents=True,exist_ok=False)
    hashes={p.name:sha256(p) for p in ROOT.iterdir() if p.is_file()}
    archive=run/'previous_formal.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(ROOT.iterdir()):
            if p.is_file():tar.add(p,arcname=p.name)
    write_json('artifacts/pipeline_1k_v1/isolation_snapshot.json',dict(path=str(archive.resolve()),sha256=sha256(archive),files=hashes))
    write_json(ROOT/'source_isolation.json',dict(version='source_isolation_v1',adjudication_path=str(adjudications),adjudication_sha256=sha256(adjudications),groups=groups,excluded_ids=sorted(excluded),source_groups=aliases,human_review=None,evidence_verified=False))
    compile_reviews()
    after=read_jsonl(ROOT/'inputs.jsonl');new_ids={r['pair_id'] for r in after}
    if any(r['split']!=splits[r['pair_id']] for r in after if r['pair_id'] in splits):raise ValueError('retained split changed')
    if new_ids&excluded:raise ValueError('excluded source survived')
    write_json('artifacts/pipeline_1k_v1/isolation_applied.json',dict(removed_ids=sorted(set(splits)-new_ids),added_ids=sorted(new_ids-set(splits)),retained_splits_unchanged=True,groups=len(groups),sources=len(new_ids),inputs_sha256=sha256(ROOT/'inputs.jsonl'),supervision_sha256=sha256(ROOT/'supervision.jsonl'),source_isolation_sha256=sha256(ROOT/'source_isolation.json'),limitations='Conservative reviewed related-source groups; retrieval is not exhaustive and independent_final remains false.'))


if __name__=='__main__':main()
