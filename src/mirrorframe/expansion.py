"""Prepare a versioned, answer-blind development expansion and reserve queue.

Usage: python -m mirrorframe.expansion prepare --out data/annotations/expansion_v1.
Reads immutable audit/source images, legacy questions and accepted v2 IDs. Outputs
split-preserving stratified candidates, blind inputs and provenance; never labels
new candidates as human reviewed or changes existing data/split assignments.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageOps
from .io import read_jsonl, write_jsonl, write_json, sha256, safe_image

MANIFEST=Path('artifacts/audit/manifest.jsonl')
IMAGES=Path('data/mirrorqa_dedup_v1/images')
ACCEPTED=Path('data/annotations/assisted_reviewed_v2/pairs.jsonl')
PILOT=Path('data/pilot_v1/selection.jsonl')
SEED=20261005


def dhash(image):
    pixels=list(image.convert('L').resize((9,8)).getdata())
    value=0
    for y in range(8):
        for x in range(8):value=(value<<1)|int(pixels[y*9+x]>pixels[y*9+x+1])
    return value


def select_candidates(manifest, existing, quarantined, seed=SEED):
    """Freeze queues without reading labels, options or model predictions."""
    used_groups={r['source_group'] for r in manifest if r['sample_id'] in existing}
    selected=[];reserves=[];rng=random.Random(seed)
    for split,new_split,n in [('train','train',180),('val','dev',40)]:
        for part in ('human_upper_limb','human_lower_limb'):
            pool=sorted((r for r in manifest if r['split']==split and r['image'].startswith(part)
                         and r['sample_id'] not in existing|quarantined and r['source_group'] not in used_groups),key=lambda r:r['sample_id'])
            rng.shuffle(pool)
            seen=set();unique=[]
            for r in pool:
                if r['source_group'] in seen:continue
                seen.add(r['source_group']);unique.append(r)
            if len(unique)<n:raise ValueError(f'insufficient safe pool for {split}/{part}: {len(unique)} < {n}')
            for rank,r in enumerate(unique):
                item=dict(r,pilot_split=new_split,part=part,stratum_rank=rank+1)
                (selected if rank<n else reserves).append(item)
    return selected,reserves


def prepare(out):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    manifest=read_jsonl(MANIFEST);old=read_jsonl(PILOT);accepted=read_jsonl(ACCEPTED)
    existing={r['sample_id'] for r in old};existing|={r['pair_id'] for r in accepted}
    out.mkdir(parents=True)
    write_json(out/'status.json',dict(status='preparing',accepted_new_pairs=0))
    features=[];seen={};groups=defaultdict(set)
    for i,r in enumerate(manifest):
        path=safe_image(IMAGES,r['image'])
        digest=sha256(path)
        if digest!=r['sha256']:raise ValueError(f'image hash changed: {r["sample_id"]}')
        if digest in seen:raise ValueError('duplicate bytes in source manifest')
        seen[digest]=r['sample_id'];groups[r['source_group']].add(r['split'])
        with Image.open(path) as image:
            if image.size!=(r['width'],r['height']):raise ValueError('image dimensions changed')
            image.load();a=dhash(image);b=dhash(ImageOps.mirror(image))
        features.append(dict(sample_id=r['sample_id'],dhash=f'{a:016x}',mirrored_dhash=f'{b:016x}'))
        if (i+1)%500==0:print('IMAGE',i+1,len(manifest),flush=True)
    if any(len(v)>1 for v in groups.values()):raise ValueError('source group split overlap')
    write_jsonl(out/'image_fingerprints.jsonl',features)
    near=[];quarantined=set();ints=[(int(r['dhash'],16),int(r['mirrored_dhash'],16)) for r in features]
    limb={i for i,r in enumerate(manifest) if r['image'].startswith(('human_upper_limb','human_lower_limb'))}
    for i,(a,b) in enumerate(ints):
        for j in range(i):
            if i not in limb and j not in limb:continue
            direct=(a^ints[j][0]).bit_count();mirrored=(a^ints[j][1]).bit_count()
            if min(direct,mirrored)<=8:
                near.append(dict(a=manifest[i]['sample_id'],b=manifest[j]['sample_id'],distance=direct,
                                 mirrored_distance=mirrored,cross_split=manifest[i]['split']!=manifest[j]['split'],
                                 disposition='quarantine from new selection only; similarity candidate, not proven duplicate'))
                quarantined.update((manifest[i]['sample_id'],manifest[j]['sample_id']))
    write_jsonl(out/'near_candidates.jsonl',near)
    selected,reserves=select_candidates(manifest,existing,quarantined)
    source={r['image']:r for r in read_jsonl('data/mirrorqa_dedup_v1/vqa_files/all.jsonl')}
    # Explicitly whitelist question text. Legacy answers/options never enter output.
    blind=[dict(schema_version='1.0',sample_id=r['sample_id'],image=r['image'],question=source[r['image']]['question'],
                image_width=r['width'],image_height=r['height'],target_box=None,owner_box=None,keypoints={},
                identity=None,visibility=None,answerable=None,target_description='',owner_description='',
                difficulty_tags=[],notes='',annotator_id='',status='pending') for r in selected]
    write_jsonl(out/'selection.jsonl',selected);write_jsonl(out/'reserve_queue.jsonl',reserves);write_jsonl(out/'blind_packet.jsonl',blind)
    protocol=dict(stage='development_expansion_v1',seed=SEED,source_manifest=str(MANIFEST),source_manifest_sha256=sha256(MANIFEST),
        accepted_parent=str(ACCEPTED),accepted_parent_sha256=sha256(ACCEPTED),pilot_selection_sha256=sha256(PILOT),
        question_source_sha256=sha256('data/mirrorqa_dedup_v1/vqa_files/all.jsonl'),
        target_valid_sources=dict(train=320,dev=80),existing_valid_sources=dict(Counter(r['split'] for r in accepted if r['frame']=='body')),
        candidate_sources=dict(Counter(r['pilot_split'] for r in selected)),reserve_sources=dict(Counter(r['pilot_split'] for r in reserves)),
        candidate_policy='180 train and40 dev per upper/lower stratum, random without replacement; extra candidates allow human exclusions; never select by answer or evaluation outcome',
        final_quota_policy='After human review, retain all accepted records; take earliest valid stratum ranks to reach160 upper+160 lower train and40+40 dev including existing accepted pairs; excess reviewed records remain versioned reserve',
        quarantine_policy='all endpoints of dHash<=8 direct/mirrored candidate edges withheld from new selection; original data unchanged, no claimed true duplicate labels',
        image_count_verified=len(manifest),near_candidate_edges=len(near),quarantined_ids=len(quarantined),source_group_cross_split=False,
        prior_pilot_ids_excluded=len(existing),unknown_upstream_sources=sum(r['upstream_source']=='unknown' for r in selected),
        method_freeze='Existing fixed_tool_v1 six groups/model/prompts/tool rules remain baseline for added dev; any new tool method must be versioned and frozen before new dev evaluation; no evaluation before human acceptance',
        human_gate='Automatic preannotation, assistant supervision, explicit user review. Pending candidates are not accepted labels.',
        scope='Existing corpus development expansion, not newly sourced independent final; dhash is non-exhaustive and sequence provenance can be unknown',evidence_verified=False)
    protocol['artifact_sha256']={p.name:sha256(p) for p in out.iterdir() if p.is_file() and p.name!='status.json'}
    write_json(out/'protocol.json',protocol);write_json(out/'status.json',dict(status='selected_pending_preannotation',candidate_sources=len(selected),accepted_new_pairs=0))
    print(json.dumps({k:protocol[k] for k in ['candidate_sources','reserve_sources','near_candidate_edges','quarantined_ids']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare']);parser.add_argument('--out',default='data/annotations/expansion_v1');args=parser.parse_args();prepare(args.out)
