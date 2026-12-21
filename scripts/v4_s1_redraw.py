"""Redraw quarantined review samples from surviving members of their original batches.

Usage: RUN REPORT NEW_RUN. Copy the sealed parent files byte-for-byte without
reading reserved labels as records. Only the review schedule and seal change.
"""
from pathlib import Path
import random
import shutil
import sys

from v4_s1_packet import read, save
from v4_s1_verify import filehash, require, review_check
from v4_s1_sources import SEED


def redraw(groups,excluded,seed):
    rng=random.Random(seed)
    result=[]
    for index,b in enumerate(groups,1):
        if b['sample'] not in excluded:
            continue
        valid=[k for k in b['group'] if k not in excluded]
        if valid:
            result.append(dict(parent_batch=index,sample=rng.choice(valid),group=valid))
    return result


def build(run,report,dest):
    base=run/'cohort'
    audit=read(report/'audit.json')
    seal=read(base/'manifest.json')
    require(filehash(base/'manifest.json')==audit['manifest_sha256'] and
            filehash(report/'quarantine.json')==audit['quarantine_sha256'],'audit mismatch')
    files=['reserved.public.json','reserved.private.json','sources.json']
    for key in files+['reserved.review.json']:
        require(filehash(base/key)==seal['files'][key],'original split mismatch')
    groups=read(base/'reserved.review.json')
    public=read(base/'reserved.public.json')
    review_check(public,groups)
    blocked=set(read(report/'quarantine.json')['suspect']['reserved'])
    excluded={r['id'] for r in public if r['image_sha256'] in blocked}
    rows=redraw(groups,excluded,SEED+3)
    require(rows,'no draws needed')
    dest.mkdir()
    cohort=dest/'cohort'
    cohort.mkdir()
    for key in files:
        shutil.copyfile(base/key,cohort/key)
    save(cohort/'reserved.review.json',rows)
    save(cohort/'manifest.json',dict(
        parent=audit['manifest_sha256'],quarantine=audit['quarantine_sha256'],
        parent_batches=[b['parent_batch'] for b in rows],seed=SEED+3,required_samples=len(rows),
        actual_human_reviews=0,evidence_verified=False,status='pending_human_and_provenance_review',
        files={p.name:filehash(p) for p in sorted(cohort.iterdir())}))


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
