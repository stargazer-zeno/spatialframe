"""Make immutable candidate splits for the COCO limb contrast pilot. Run with RUN.

Reads history and queue/inventory JSON, outputs hidden annotations, opaque public
rows, order-locked human sampling and a candidate-only manifest. No VLM inference.
"""
from collections import Counter
import json
from pathlib import Path
import random
import sys

import numpy as np
from v4_s1_history import digest
from v4_s1_sources import SEED


def dumps(o):
    return json.dumps(o,ensure_ascii=False,sort_keys=True)


def save(p,o):
    with p.open('x') as f:
        print(dumps(o),file=f)


def read(p):
    return json.loads(p.read_bytes())


def screen(history,items):
    history_hash=np.array(list(history['hashes'].values()),dtype=np.uint64).ravel()
    exact=set(history['legacy_sha'])|set(history['hashes'])
    ids=set(history['coco_ids'])
    photos=set()
    seen=[]
    good=[]
    excluded={}
    for r in items:
        k=r['coco']
        if 'error' in r:
            excluded[k]='network'
        elif k in ids or r['sha'] in exact:
            excluded[k]='id_or_sha'
        elif r['flickr']//100000 in photos:
            excluded[k]='flickr_block'
        elif min(int(np.bitwise_count(history_hash ^ np.uint64(h)).min()) for h in r['dh'])<=8:
            excluded[k]='history_near'
        elif any((h^j).bit_count()<=8 for h in r['dh'] for j in seen):
            excluded[k]='cohort_near'
        else:
            good.append(r)
            photos.add(r['flickr']//100000)
            seen.extend(r['dh'])
    return good,excluded


def sentence(part,high,body,variant):
    level='higher' if high else 'lower'
    prompt = (f"Is it the person's anatomical left or right {part}?" if body else
              "Is it in the left or right half of the image?")
    if variant=='paraphrase':
        scope="the person's anatomical side" if body else 'the side of the picture relative to its vertical centerline'
        return f'Of the two {part}s, look at the one that appears {level} in the picture. Which side is it on? Use {scope}.'
    lead="Suppose the lighting changes slightly while the person and camera stay still. " if variant=='irrelevant' else ''
    return f'{lead}Consider the {part} that appears {level} in the picture. {prompt}'


def make_group(r,slot,rng):
    part=rng.choice(sorted(r['parts']))
    xy=r['parts'][part]
    body=bool(rng.getrandbits(1))
    high=bool(rng.getrandbits(1))
    variants=['base','frame','entity','irrelevant' if slot%2 else 'paraphrase']
    for kind in variants:
        is_body=body^(kind=='frame')
        upper=high^(kind=='entity')
        text=sentence(part,upper,is_body,kind)
        ref=0 if (xy[0][1]<xy[1][1])==upper else 1
        target=ref if is_body else int(xy[ref][0]>r['size'][0]/2)
        uid=digest((r['sha']+'|'+text).encode())
        yield (dict(id=uid,image_sha256=r['sha'],question=text,options=['left','right']),
               dict(id=uid,group=r['sha'],kind=kind,body=is_body,part=part,upper=upper,
                    answer=target,anatomical_index=ref,human_review=None,evidence_verified=False,
                    ambiguity='pending_review',observer='subject' if is_body else 'image'))


def build(run):
    queue=read(run/'queue.json')
    with (run/'inventory.jsonl').open() as f:
        items=list(map(json.loads,f))
    if len(items)!=len(queue) or any(any(v!=r[k] for k,v in q.items()) for q,r in zip(queue,items)):
        raise ValueError('queue changed or download still active')
    history=read(run/'history.json')
    pool,excluded=screen(history,items)
    print('eligible',len(pool),'excluded',Counter(excluded.values()))
    if len(pool)<360:
        raise ValueError('insufficient candidates')
    rng=random.Random(SEED+1)
    rng.shuffle(pool)
    dest=run/'cohort'
    dest.mkdir()
    save(dest/'excluded.json',excluded)
    selected=pool[:360]
    save(dest/'sources.json',{r['sha']:r for r in selected})
    splits={}
    for name,sub in [('dev',selected[:60]),('reserved',selected[60:])]:
        pairs=[pair for slot,r in enumerate(sub) for pair in make_group(r,slot,rng)]
        rng.shuffle(pairs)
        public,truth=map(list,zip(*pairs))
        save(dest/(name+'.public.json'),public)
        save(dest/(name+'.private.json'),truth)
        samples=[]
        for i in range(0,len(public),20):
            batch=[r['id'] for r in public[i:i+20]]
            samples.append(dict(sample=rng.choice(batch),group=batch))
        save(dest/(name+'.review.json'),samples)
        splits[name]=dict(groups=len(sub),questions=len(public),required_samples=len(samples),
                          coco_split=dict(Counter(r['split'] for r in sub)))
    manifest=dict(seed=SEED+1,per_group=20,status='pending_human_and_provenance_review',
                  evidence_verified=False,actual_human_reviews=0,eligible=len(pool),
                  exclusions=dict(Counter(excluded.values())),splits=splits,
                  historical=dict(index=len(history['hashes']),v3=history['assets'],coco_ids=len(history['coco_ids'])),
                  files={p.name:digest(p.read_bytes()) for p in sorted(dest.iterdir())},
                  inputs={k:digest((run/k).read_bytes()) for k in ('queue.json','history.json','inventory.jsonl')})
    save(dest/'manifest.json',manifest)
    print(splits)


if __name__=='__main__':
    build(Path(sys.argv[1]))
