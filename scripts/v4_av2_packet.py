"""Freeze a city-separated AV2 pilot, private relations and opaque marked images.

Usage: CACHE RUN. Uses only metadata and source photos before any model run.
Draw three identical-size rings on projected centers, never ground-truth boxes.
"""
from collections import Counter
import io
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw

from v4_s1_history import digest
from v4_s1_packet import read, save
from v4_s1_verify import require, filehash
from v4_av2_sources import SEED

COLORS={'red':(255,0,0),'blue':(0,0,255),'green':(0,255,0)}
DEV=('WDC','PAO')


def marked(data,centers,names):
    image=Image.open(io.BytesIO(data)).convert('RGB')
    pen=ImageDraw.Draw(image)
    for name,(u,v) in zip(names,centers):
        x,y=round(u),round(v)
        for radius,color,thick in [(19,'black',10),(18,'white',8),(17,COLORS[name],6)]:
            pen.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=thick)
    output=io.BytesIO()
    image.save(output,'PNG',compress_level=1)
    return output.getvalue()


def sentence(viewer,target,body,kind):
    if kind=='paraphrase':
        frame=(f'Use the vehicle marked {viewer} as your viewpoint, looking straight ahead through its windshield.'
               if body else f'Use the picture plane and the {viewer} ring as your reference.')
        return f'{frame} On which side, left or right, is the vehicle with the {target} ring?'
    first=('Imagine the radio is on. The vehicles and camera stay still. ' if kind=='irrelevant' else '')
    frame=(f'Imagine sitting in the vehicle with the {viewer} ring, facing the front of that vehicle.'
           if body else f'In the image, compare the ring positions relative to the vehicle with the {viewer} ring.')
    return f'{first}{frame} Is the vehicle with the {target} ring to the left or to the right?'


def questions(row,names,sha,slot,rng):
    a=row['aligned']
    body=bool(rng.getrandbits(1))
    idx=rng.randrange(1,3)
    for kind in ('base','frame','entity','irrelevant' if slot%2 else 'paraphrase'):
        j=3-idx if kind=='entity' else idx
        driver=body^(kind=='frame')
        question=sentence(names[0],names[j],driver,kind)
        uid=digest((sha+'|'+question).encode())
        answer=int(a['lateral'][j-1]<0 if driver else a['uv'][j][0]>a['uv'][0][0])
        yield (dict(id=uid,image_sha256=sha,question=question,options=['left','right']),
               dict(id=uid,group=sha,kind=kind,body=driver,viewer=names[0],target=names[j],
                    observer='driver' if driver else 'camera',answer=answer,
                    target_track=a['vehicles'][j]['track_uuid'],viewer_track=a['vehicles'][0]['track_uuid'],
                    ambiguity='pending_visibility_and_heading',human_review=None,evidence_verified=False))


def freeze(cache,run):
    rows={r['key']:r for r in read(run/'frames.json')}
    pool=read(run/'pool.json')
    valid=set(sum(pool['selected'].values(),[]))
    ordered=[rows[k] for k in read(run/'log_queue.json') if k in valid]
    splits={'dev':[r for r in ordered if r['city'] in DEV][:60],
            'reserved':[r for r in ordered if r['city'] not in DEV][:300]}
    print('pool',Counter(r['city'] for r in ordered),flush=True)
    require(len(splits['dev'])==60 and len(splits['reserved'])==300,'small source pool')
    cohort=run/'cohort'
    cohort.mkdir()
    (cohort/'marked').mkdir()
    rng=random.Random(SEED+1)
    meta={}
    for split,selected in splits.items():
        sources={}
        pairs=[]
        for i,row in enumerate(selected):
            a=row['aligned']
            names=list(COLORS)
            rng.shuffle(names)
            img=cache/'photos'/(Path(row['key']).name+'.jpg')
            data=img.read_bytes()
            require(digest(data)==row['sha'],'photo changed')
            b=marked(data,a['uv'],names)
            sha=digest(b)
            with (cohort/'marked'/(sha+'.png')).open('xb') as f:
                f.write(b)
            sources[sha]=dict(key=row['key'],names=names,raw_sha256=row['sha'],path=row['path'])
            pairs.extend(questions(row,names,sha,i,rng))
        rng.shuffle(pairs)
        public,private=map(list,zip(*pairs))
        batches=[]
        for i in range(0,len(public),20):
            group=[r['id'] for r in public[i:i+20]]
            batches.append(dict(group=group,sample=rng.choice(group)))
        for k,out in [('sources',sources),('public',public),('private',private),('review',batches)]:
            save(cohort/f'{split}.{k}.json',out)
        meta[split]=dict(cities=dict(Counter(r['city'] for r in selected)),photos=len(sources),
                         questions=len(public),draws=len(batches))
        print(split,meta[split],flush=True)
    manifest=dict(seed=SEED+1,order_seed=SEED,actual_human_reviews=0,evidence_verified=False,
        splits=meta,status='pending_blind_review',dev_cities=DEV,license='CC BY-NC-SA 4.0',
        inputs={k:filehash(run/k) for k in ['log_queue.json','logs.json','scan.jsonl','frames.json','pool.json']},
        files={p.name:filehash(p) for p in sorted(cohort.glob('*.json'))})
    save(cohort/'manifest.json',manifest)


if __name__=='__main__':
    freeze(*map(Path,sys.argv[1:]))
