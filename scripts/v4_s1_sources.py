"""Select and fetch CC BY COCO photos for proposed v4 language contrasts.

Run with SOURCE_CACHE and RUN. Needs the pinned COCO 2017 annotations zip in
SOURCE_CACHE. Selection uses visible paired landmarks, never model performance.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

from PIL import Image
import requests

from v4_s1_history import describe, digest

PIN='113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268'
SEED=20261221
JOINTS={'wrist':9,'elbow':7,'knee':13,'ankle':15}


def inventory(cache):
    archive=cache/'annotations.zip'
    if digest(archive.read_bytes())!=PIN:
        raise ValueError('annotation fingerprint mismatch')
    pool=[]
    with ZipFile(archive) as z:
        for split in ('val2017','train2017'):
            a=json.loads(z.read(f'annotations/person_keypoints_{split}.json'))
            images={i['id']:i for i in a['images']}
            freq=collections.Counter(r['image_id'] for r in a['annotations'])
            names=a['categories'][0]['keypoints']
            for r in a['annotations']:
                im=images[r['image_id']]
                if im['license']!=4 or freq[im['id']]!=1 or r['iscrowd']:
                    continue
                h,w=im['height'],im['width']
                if r['bbox'][3]<.38*h or min(h,w)<250:
                    continue
                p=r['keypoints']
                parts={}
                for label,j in JOINTS.items():
                    if names[j:j+2]!=['left_'+label,'right_'+label]:
                        raise ValueError('unexpected index')
                    if any(p[3*k+2]!=2 for k in [5,6,j,j+1]):
                        continue
                    x,y,_,u,v,_=p[3*j:3*j+6]
                    if abs(y-v)<max(24,h*.08) or min(abs(x-w/2),abs(u-w/2))<w*.04:
                        continue
                    parts[label]=[[x,y],[u,v]]
                if not parts:
                    continue
                photo=Path(im['flickr_url']).name.split('_')[0]
                pool.append(dict(coco=im['id'],annotation=r['id'],flickr=int(photo),split=split,
                                 license_id=4,flickr_url=im['flickr_url'],size=[w,h],parts=parts,
                                 url='https://s3.amazonaws.com/images.cocodataset.org/'+split+'/'+im['file_name']))
            del a
    random.Random(SEED).shuffle(pool)
    return sorted(pool,key=lambda r:r['split']!='val2017')


def fetch(item,cache):
    path=cache/'images'/f"{item['coco']}.jpg"
    for attempt in range(3):
        try:
            if path.exists():
                data=path.read_bytes()
            else:
                response=requests.get(item['url'],timeout=(8,25))
                response.raise_for_status()
                data=response.content
            with Image.open(io.BytesIO(data)) as im:
                if list(im.size)!=item['size'] or im.format!='JPEG':
                    raise ValueError('image mismatch')
            sha=digest(data)
            hashes=describe(data,sha)
            if not path.exists():
                with path.open('xb') as f:
                    f.write(data)
            return dict(item,sha=sha,dh=hashes)
        except (OSError,ValueError) as exc:
            if attempt==2:
                return dict(item,error=type(exc).__name__)
            time.sleep(attempt+1)


def download(cache,run):
    (cache/'images').mkdir(exist_ok=True)
    pool=inventory(cache)
    print(len(pool),collections.Counter(p for r in pool for p in r['parts']),flush=True)
    # Commit the candidate order before observing any network outcomes.
    candidates=pool[:520]
    with (run/'queue.json').open('x') as f:
        json.dump(candidates,f)
    with (run/'inventory.jsonl').open('x') as f, ThreadPoolExecutor(8) as ex:
        for i,row in enumerate(ex.map(lambda r:fetch(r,cache),candidates),1):
            print(json.dumps(row),file=f,flush=True)
            if i%50==0:
                print(i,flush=True)


if __name__=='__main__':
    download(*map(Path,sys.argv[1:]))
