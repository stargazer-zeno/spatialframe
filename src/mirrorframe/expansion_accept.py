"""Accept fully reviewed expansion data and select frozen source quotas.

Usage: python -m mirrorframe.expansion_accept --submission JSONL.
Inputs frozen packets, user submission and accepted v2; outputs immutable v3
main/reserve pairs, original submission archive, change audit and hashes.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from .assisted import validate_review, export_reviewed_pairs
from .annotations import index_unique
from .io import read_jsonl, write_jsonl, write_json, sha256

ROOT=Path('data/annotations/expansion_v1')
OUT=Path('data/annotations/assisted_reviewed_v3')


def choose_pairs(parent, candidates, selections, old_selections):
    """Keep every parent pair, filling strata by frozen rank, never by answers."""
    ids={r['pair_id'] for r in parent}
    if ids & {r['pair_id'] for r in candidates}:raise ValueError('parent overlap')
    all_rows=parent+candidates
    if len({r['sample_id'] for r in all_rows})!=len(all_rows):raise ValueError('duplicate question')
    groups={}
    for r in all_rows:groups.setdefault(r['pair_id'],[]).append(r)
    sources={}
    for pid,rows in groups.items():
        if len(rows)!=2 or {r['frame'] for r in rows}!={'body','screen'}:raise ValueError('incomplete pair')
        if len({(r['source_group'],r['image'],r['split']) for r in rows})!=1:raise ValueError('inconsistent pair')
        sg=rows[0]['source_group']
        if sg in sources:raise ValueError('duplicate source group')
        sources[sg]=pid
    selected=set(ids);counts=Counter((r['split'],old_selections[r['pair_id']]['part']) for r in parent if r['frame']=='body')
    for split,quota in [('train',160),('dev',40)]:
        for part in ('human_upper_limb','human_lower_limb'):
            pool=sorted([pid for pid in groups if pid not in ids and selections[pid]['pilot_split']==split and selections[pid]['part']==part],key=lambda pid:(selections[pid]['stratum_rank'],pid))
            need=quota-counts[(split,part)]
            if need<0 or len(pool)<need:raise ValueError('insufficient or exceeded stratum quota')
            selected.update(pool[:need])
    return [r for r in all_rows if r['pair_id'] in selected],[r for r in candidates if r['pair_id'] not in selected]


def accept(submission):
    submission=Path(submission);base=index_unique(read_jsonl(ROOT/'packet.jsonl'));rows=index_unique(read_jsonl(submission))
    if set(base)!=set(rows):raise ValueError('packet IDs differ')
    for sid,r in rows.items():
        errors=validate_review(r,base[sid])
        if errors:raise ValueError(f'{sid}: {errors}')
    protocol=json.loads((ROOT/'protocol.json').read_text());parent_path=Path(protocol['accepted_parent'])
    if sha256(parent_path)!=protocol['accepted_parent_sha256']:raise ValueError('parent changed')
    for name,digest in protocol['artifact_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('frozen selection changed')
    OUT.mkdir(parents=True,exist_ok=False)
    archive=Path('data/annotations/submissions/expansion_v1')/(sha256(submission)+'.jsonl');archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.exists() and sha256(archive)!=sha256(submission):raise ValueError('archive conflict')
    if not archive.exists():shutil.copyfile(submission,archive)
    # Accepted records are compact evidence, distinct from the original user file.
    write_jsonl(OUT/'accepted_reviews.jsonl',list(rows.values()))
    export_reviewed_pairs(ROOT/'packet.jsonl',submission,ROOT/'selection.jsonl',OUT/'all_new_pairs.jsonl')
    parent=read_jsonl(parent_path);new=read_jsonl(OUT/'all_new_pairs.jsonl')
    sel=index_unique(read_jsonl(ROOT/'selection.jsonl'));old=index_unique(read_jsonl('data/pilot_v1/selection.jsonl'))
    main,reserve=choose_pairs(parent,new,sel,old)
    write_jsonl(OUT/'pairs.jsonl',main);write_jsonl(OUT/'reserve_pairs.jsonl',reserve)
    old_ids={r['sample_id'] for r in parent}
    added_dev=[r for r in main if r['split']=='dev' and r['sample_id'] not in old_ids]
    from .paired_diagnostic import select
    write_jsonl(OUT/'evaluation_pairs.jsonl',select(parent,'smoke')+added_dev)
    fields=Counter();completion=Counter();correction=Counter()
    for sid,r in rows.items():
        for k,v in base[sid]['machine']['initial_fields'].items():
            if r.get(k)!=v:
                fields[k]+=1
                (completion if v is None or v=='unknown' else correction)[k]+=1
    write_json(OUT/'review_changes.json',dict(records=len(rows),changed_fields=dict(fields),missing_or_unknown_field_completions=dict(completion),other_field_changes=dict(correction),scope='Field edits, not localization accuracy; partial point completion can occur within keypoints changes.'))
    counts=Counter(r['split'] for r in main if r['frame']=='body')
    files=[p for p in OUT.iterdir() if p.is_file()]
    manifest=dict(parent=str(parent_path),parent_sha256=sha256(parent_path),submission_original_path=str(submission),submission_sha256=sha256(submission),raw_submission_archive=str(archive),
        protocol='assisted_single_human_v1',pairs=len(main)//2,questions=len(main),sources=dict(counts),new_valid_pairs=len(new)//2,reserve_pairs=len(reserve)//2,new_dev_pairs=len(added_dev)//2,
        quota_policy=protocol['final_quota_policy'],evidence_verified=False,artifact_sha256={str(p):sha256(p) for p in files})
    write_json(OUT/'manifest.json',manifest);return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--submission',required=True)
    print(json.dumps(accept(p.parse_args().submission),ensure_ascii=False,indent=2))
