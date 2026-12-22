"""Measure new driver viewpoints on all AV2 dev RGB triples, without labels.

Usage: AV2_RUN S2_RUN NEW_DIR. Verify unchanged S1/S2 sensor caches, run
missing crops on CPU and seal all six ordered vehicle relations per image.
Only marked RGB, public questions and visual observations reach decisions.
"""
import io
import json
import math
from pathlib import Path
import sys
import time
from itertools import permutations

import cv2
import numpy as np
from PIL import Image
import torch

from mirrorframe.av2_input_v4 import assign, parse, rings, solve
from v4_av2_dev import Observer, verify_weights
from v4_av2_packet import COLORS, sentence
from v4_s1_history import digest
from v4_s2_av import counterfactual
from v4_s2_probes import probe, viewer_crop
from v4_s3_assets import sha
from v4_s3_population import checked, write

PLAN='d7fcb32fed657def622567bcb7094d67c6e22a6e4977e607fa9dc5913a9c49b8'
PUBLIC='97c57098daef4f8dc8360800fd15fa7b653c1fdf0a20ebca040a762459e5eeeb'
PROBES='2835b5b4e47dd6e8f860668c5ab2600797711abfc2a56d9ff1c600931c675d88'
OPTIONS=['left','right']


def queries(key):
    for viewer,target in permutations(sorted(COLORS),2):
        text=sentence(viewer,target,True,'base')
        uid=digest((key+'|'+text).encode())
        yield dict(id=uid,image_sha256=key,question=text,options=OPTIONS)


def sources(av,s2):
    checked(Path('reports/v4_s3i_spatial/protocol.md'),PLAN)
    orig=json.loads(checked(Path('reports/v4_av2_pilot/predictions.json'),PUBLIC))
    meta=json.loads(checked(s2/'probe_manifest.json',PROBES))
    for name,h in orig['source'].items():
        checked(Path(name),h)
    checked(Path('scripts/v4_s2_probes.py'),meta['code'])
    if (meta['initial']!=orig['files']['observations.json'] or meta['input']!=orig['input']
            or meta['revisions']!=orig['revisions']):
        raise ValueError('initial observations')
    rows=json.loads(checked(av/'cohort/dev.public.json',orig['input']))
    obs=json.loads(checked(av/'dev/observations.json',meta['initial']))
    viewers={}
    for row in rows:
        key=row['image_sha256']
        name=parse(row['question']).viewer
        if viewers.setdefault(key,name)!=name:
            raise ValueError('unexpected previous viewer')
    if (len(rows)!=240 or len(viewers)!=60 or set(viewers)!=set(obs)
            or {k+'.json' for k in viewers}!=set(meta['files'])):
        raise ValueError('dev scope')
    return viewers,obs,meta


def clean_image(av,key,state):
    raw=checked(av/'cohort/marked'/(key+'.png'),key)
    image=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
    marks=rings(image)
    if marks!=state['rings'] or not marks:
        raise ValueError('ring mismatch')
    mask=np.zeros(image.shape[:2],np.uint8)
    for loc in marks.values():
        cv2.circle(mask,tuple(map(round,loc)),21,255,thickness=-1)
    return Image.fromarray(cv2.inpaint(image,mask,3,cv2.INPAINT_TELEA))


def observe(sensor,image,state,old_viewer,stored):
    bank={}
    for name in sorted(COLORS):
        t=time.monotonic()
        k=state['match'][name]
        if k!=assign(state['rings'][name],state['dets']):
            raise ValueError('old assignment')
        full=state['oa'] if name==old_viewer else None
        if name!=old_viewer and k is not None:
            full=sensor.oa(viewer_crop(image,state['dets'][k]['box'],.56))
        full_seconds=time.monotonic()-t
        new=name not in stored
        if new:
            item=probe(sensor,image,state['rings'][name],True)
        else:
            item=stored[name].copy()
            j=item['best']
            if j!=assign(state['rings'][name],item['dets']):
                raise ValueError('local assignment')
            if j is not None and item['oa'] is None:
                start=time.monotonic()
                item['oa']=sensor.oa(viewer_crop(image,item['dets'][j]['box'],.56))
                item['oa_sec']=time.monotonic()-start
        if (k is None)!=(full is None) or (item['best'] is None)!=(item['oa'] is None):
            raise ValueError('unbound crop')
        bank[name]=dict(full=full,local=item,new_full=int(name!=old_viewer and k is not None),
                        new_detect=int(new),new_local=int(item['oa'] is not None and name!=old_viewer),
                        full_seconds=full_seconds)
    return bank


def decide(question,options,initial,bank):
    query=parse(question)
    if not query or not query.body or options!=OPTIONS:
        raise ValueError('not a driver question')
    v,t=query.viewer,query.target
    orientation=bank[v]['full']
    yaw=math.radians(orientation['azimuth_deg']) if orientation else None
    state=dict(initial,oa=orientation,yaw=yaw)
    result=solve(query,state,options)
    # Target localization does not request, use or charge a target heading.
    local={v:bank[v]['local'],t:dict(bank[t]['local'],oa=None,oa_sec=0.)}
    decisions={}
    for name,steps in [('base',[]),('viewer',['viewer']),('target',['target']),('both',['viewer','target'])]:
        decisions[name]=counterfactual(query,state,options,steps,{'local':local})
    if decisions['base']['y']!=result['pred']['ray_height']:
        raise ValueError('incorrect control')
    return dict(screen=result['pred']['screen'],heading=result['pred']['heading'],decisions=decisions)


def run(av,s2,dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    viewers,obs,meta=sources(av,s2)
    dest.mkdir(parents=True)
    (dest/'observations').mkdir()
    start=time.monotonic()
    if verify_weights()!=meta['revisions']:
        raise ValueError('weights')
    sensor=Observer()
    files={}
    pred={}
    print('ready',round(time.monotonic()-start,1),flush=True)
    for n,key in enumerate(sorted(viewers),1):
        name=key+'.json'
        old=json.loads(checked(s2/'probes'/name,meta['files'][name]))['local']
        image=clean_image(av,key,obs[key])
        bank=observe(sensor,image,obs[key],viewers[key],old)
        files[name]=write(dest/'observations'/name,bank)
        for row in queries(key):
            pred[row['id']]=decide(row['question'],row['options'],obs[key],bank)
        if n%5==0:
            print(n,'images',len(pred),'queries',round(time.monotonic()-start,1),flush=True)
    if len(pred)!=360:
        raise ValueError('scope')
    digest_pred=write(dest/'predictions.json',pred)
    code={k:sha(Path(k)) for k in ('scripts/v4_s3i_observe.py','scripts/v4_s2_av.py',
          'scripts/v4_av2_packet.py','scripts/v4_s2_probes.py','src/mirrorframe/av2_input_v4.py')}
    print(write(dest/'seal.json',dict(plan=PLAN,source=PUBLIC,probes=PROBES,code=code,files=files,
           predictions=digest_pred,seconds=time.monotonic()-start,evidence_verified=False)))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
