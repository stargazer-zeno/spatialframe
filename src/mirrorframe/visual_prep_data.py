"""Freeze split-preserving visual-assistance candidates without reading answers.

Run python -m mirrorframe.visual_prep_data from the task checkout. Reads existing
reserve, dedup and accepted manifests; writes a versioned queue, first batch,
blind packet, spotcheck plan and input identities. Does not accept new labels.
"""
from collections import Counter
from pathlib import Path
import random
from PIL import Image
from .io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from .annotation_sampling import make_plan

ROOT = Path('data/annotations/visual_assistance_prep_v1')
IMAGES = Path('data/mirrorqa_dedup_v1/images')
SEED = 20260920


def freeze_queue(reserve, accepted, edges):
    used = {r['source_group'] for r in accepted}
    ids = {r['pair_id'] for r in accepted}
    hashes = {r.get('sha256') for r in accepted} - {None}
    quarantine = {e[k] for e in edges for k in ('a', 'b')}
    rng = random.Random(SEED)
    queue, first, excluded = [], [], []
    for split, quota in [('train', 160), ('val', 50)]:
        for part in ('human_upper_limb', 'human_lower_limb'):
            pool = sorted((r for r in reserve if r['split'] == split and r['part'] == part), key=lambda r:r['sample_id'])
            rng.shuffle(pool)
            rank = 0
            for r in pool:
                if r['source_group'] in used or r['sample_id'] in ids or r['sha256'] in hashes or r['sample_id'] in quarantine:
                    excluded.append(dict(sample_id=r['sample_id'], reason='existing_source_exact_duplicate_or_quarantine'))
                    continue
                used.add(r['source_group']); hashes.add(r['sha256']); ids.add(r['sample_id']); rank += 1
                row = dict(r, stratum_rank=rank, destination='train' if split=='train' else 'internal_eval', candidate_seed=SEED)
                queue.append(row)
                if rank <= quota:first.append(row)
    return queue, first, excluded


def main():
    if ROOT.exists():raise FileExistsError(ROOT)
    parent = Path('data/annotations/expansion_v1')
    main_path = Path('data/annotations/assisted_reviewed_v3/pairs.jsonl')
    reserve_path = main_path.with_name('reserve_pairs.jsonl')
    old = read_jsonl(main_path) + read_jsonl(reserve_path)
    audit = {r['sample_id']:r for r in read_jsonl('artifacts/audit/manifest.jsonl')}
    accepted = [dict(r, sha256=audit[r['pair_id']]['sha256']) for r in old]
    queue, selected, excluded = freeze_queue(read_jsonl(parent/'reserve_queue.jsonl'), accepted, read_jsonl(parent/'near_candidates.jsonl'))
    source = {r['image']:r for r in read_jsonl('data/mirrorqa_dedup_v1/vqa_files/all.jsonl')}
    blind=[]
    for r in selected:
        path=safe_image(IMAGES,r['image'])
        if sha256(path)!=r['sha256']:raise ValueError('changed image '+r['image'])
        with Image.open(path) as im:
            im.load()
            if im.size!=(r['width'],r['height']):raise ValueError('changed dimensions')
        blind.append(dict(schema_version='1.0',sample_id=r['sample_id'],image=r['image'],question=source[r['image']]['question'],image_width=r['width'],image_height=r['height']))
    ROOT.mkdir(parents=True)
    for name,rows in [('queue.jsonl',queue),('selection.jsonl',selected),('blind_packet.jsonl',blind),('excluded_at_freeze.jsonl',excluded)]:write_jsonl(ROOT/name,rows)
    write_json(ROOT/'spotcheck_plan.json',make_plan([r['sample_id'] for r in selected]))
    inputs=[parent/'reserve_queue.jsonl',parent/'near_candidates.jsonl',main_path,reserve_path,Path('artifacts/audit/manifest.jsonl'),Path('data/mirrorqa_dedup_v1/vqa_files/all.jsonl')]
    write_json(ROOT/'manifest.json',dict(version='visual_assistance_prep_v1',candidate_seed=SEED,spotcheck_seed=20261005,
        inventory=len(queue),first_batch=len(selected),strata=dict(Counter(r['destination']+'/'+r['part'] for r in selected)),
        accepted_new=0,human_reviewed=0,assistant_reviewed=0,status='frozen_pending_preannotation',evidence_verified=False,
        old_train_pairs=sum(r['split']=='train' for r in read_jsonl(main_path))//2,
        preserved_inputs={str(p):sha256(p) for p in inputs},artifacts={p.name:sha256(p) for p in ROOT.iterdir() if p.is_file()},
        limitations='Same corpus internal evaluation; inherited near-duplicate quarantine, not verified upstream event independence. Replacements follow frozen stratum order.'))
    print(ROOT, len(selected), flush=True)

if __name__=='__main__':main()
