"""Build a separate S1 reserve supplement and a strict membership index.

Run with RUN REPORT NEW_RUN. Uses the audited quarantine and ordered spare list,
preserves both original packets and emits a new blind draw only for replacements.
"""
from collections import Counter
import json
from pathlib import Path
import random
import sys

from v4_s1_packet import make_group, read, save
from v4_s1_verify import filehash, require, review_check
from v4_s1_sources import SEED


def supplement(run,report,dest):
    base=run/'cohort'
    audit=read(report/'audit.json')
    seal=read(base/'manifest.json')
    require(filehash(base/'manifest.json')==audit['manifest_sha256'] and
            filehash(report/'quarantine.json')==audit['quarantine_sha256'],'audit mismatch')
    require(filehash(run/'inventory.jsonl')==seal['inputs']['inventory.jsonl'],'inventory mismatch')
    for key in ('reserved.public.json','sources.json'):
        require(filehash(base/key)==seal['files'][key],'original split mismatch')
    quarantine=read(report/'quarantine.json')
    old=read(base/'reserved.public.json')
    blocked=set(quarantine['suspect']['reserved'])
    require(not quarantine['suspect']['dev'] and blocked and
            blocked.issubset(r['image_sha256'] for r in old),'invalid exclusions')
    keys=quarantine['unused_order'][:len(blocked)]
    require(len(set(keys))==len(blocked) and not set(keys).intersection(read(base/'sources.json')),
            'insufficient disjoint spares')
    records={r['sha']:r for r in map(json.loads,(run/'inventory.jsonl').read_text().splitlines())}
    rng=random.Random(SEED+2)
    pairs=[pair for i,k in enumerate(keys) for pair in make_group(records[k],i,rng)]
    rng.shuffle(pairs)
    public,private=map(list,zip(*pairs))
    draws=[]
    for i in range(0,len(public),20):
        batch=[r['id'] for r in public[i:i+20]]
        draws.append(dict(sample=rng.choice(batch),group=batch))
    review_check(public,draws)
    strict=[r for r in old if r['image_sha256'] not in blocked]+public
    counts=Counter(r['image_sha256'] for r in strict)
    require(len(counts)==300 and set(counts.values())=={4} and
            len(set(r['id'] for r in strict))==1200,'invalid membership')
    dest.mkdir()
    cohort=dest/'cohort'
    cohort.mkdir()
    save(cohort/'reserved.public.json',public)
    save(cohort/'reserved.private.json',private)
    save(cohort/'reserved.review.json',draws)
    save(cohort/'sources.json',{k:records[k] for k in keys})
    save(cohort/'strict_ids.json',[r['id'] for r in strict])
    seal=dict(parent=audit['manifest_sha256'],quarantine=audit['quarantine_sha256'],
              seed=SEED+2,per_group=20,required_samples=len(draws),added_images=len(keys),
              candidate_photos=len(counts),candidate_questions=len(strict),
              candidate_sources=dict(Counter(records[k]['split'] for k in counts)),
              actual_human_reviews=0,evidence_verified=False,status='pending_human_and_provenance_review',
              files={p.name:filehash(p) for p in sorted(cohort.iterdir())})
    save(cohort/'manifest.json',seal)
    print(seal)


if __name__=='__main__':
    supplement(*map(Path,sys.argv[1:]))
