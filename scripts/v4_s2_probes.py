"""Measure local detection and flipped-heading probes on marked AV2 dev only.

Usage: AV2_RUN NEW_RUN. Only questions, choices, marked pixels and the sealed
original public observations determine probes. Collect counterfactual outcomes
for offline comparison, not all simultaneously exposed to any policy.
"""
from collections import defaultdict
import io
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image,ImageOps
import torch

from mirrorframe.av2_input_v4 import assign, parse, rings
from v4_av2_dev import Observer,verify_weights
from v4_s1_history import digest
from v4_s1_packet import read,save
from v4_s1_verify import filehash,require


def viewer_crop(image,box,scale):
    a,b,c,d=box
    radius=max(c-a,d-b)*scale
    u,v=(a+c)/2,(b+d)/2
    return image.crop((u-radius,v-radius,u+radius,v+radius))


def align_boxes(boxes,scores,x,y,w,h):
    out=[]
    for b,p in zip(boxes,scores):
        left,top,right,bottom=b
        box=[max(0.,left+x),max(0.,top+y),min(w,right+x),min(h,bottom+y)]
        if box[2]-box[0]>15 and box[3]-box[1]>15:
            out.append(dict(box=box,score=p))
    return out


@torch.inference_mode()
def probe(obs,image,point,viewer):
    start=time.monotonic()
    w,h=image.size
    edge=round(.40*w)
    x,y=[max(0,min(round(coord-edge/2),size-edge)) for coord,size in zip(point,image.size)]
    crop=image.crop((x,y,x+edge,y+edge))
    inputs=obs.processor(images=crop,text='car. vehicle.',return_tensors='pt',
                         size={'shortest_edge':384,'longest_edge':384})
    require(tuple(inputs.pixel_values.shape[-2:])==(384,384),'unexpected detector resolution')
    result=obs.processor.post_process_grounded_object_detection(
        obs.detector(**inputs),inputs.input_ids,threshold=.15,text_threshold=.15,
        target_sizes=[(edge,edge)])[0]
    dets=align_boxes(result['boxes'].tolist(),result['scores'].tolist(),x,y,w,h)
    best=assign(point,dets)
    elapsed=time.monotonic()-start
    heading=None
    if viewer and best is not None:
        heading=obs.oa(viewer_crop(image,dets[best]['box'],.56))
    return dict(dets=dets,best=best,oa=heading,region=[x,y,edge],detect_sec=elapsed,
                oa_sec=time.monotonic()-start-elapsed if heading else 0.)


def measure(obs,rgb,initial,viewer,targets):
    marks=rings(rgb)
    require(marks==initial['rings'],'pixel mismatch')
    mask=np.zeros(rgb.shape[:2],np.uint8)
    for p in marks.values():
        cv2.circle(mask,tuple(map(round,p)),21,255,thickness=-1)
    image=Image.fromarray(cv2.inpaint(rgb,mask,3,cv2.INPAINT_TELEA))
    local={name:probe(obs,image,marks[name],name==viewer) for name in [viewer,*sorted(targets)]}
    j=initial['match'][viewer]
    mirrored=None
    if j is not None:
        t=time.monotonic()
        flipped=ImageOps.mirror(viewer_crop(image,initial['dets'][j]['box'],.68))
        result=obs.oa(flipped)
        mirrored=dict(oa=result,oa_sec=time.monotonic()-t)
    return dict(local=local,mirrored=mirrored)


def collect(av,run):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    seal=read(Path('reports/v4_av2_pilot/predictions.json'))
    public=av/'cohort/dev.public.json'
    initial=av/'dev/observations.json'
    require(filehash(public)==seal['input'] and filehash(initial)==seal['files'][initial.name],'input drift')
    require(verify_weights()==seal['revisions'],'revisions')
    raw=read(initial)
    requests=defaultdict(set)
    for r in read(public):
        q=parse(r['question'])
        if q.body:
            requests[r['image_sha256'],q.viewer].add(q.target)
    require(len(requests)==60,'viewer coverage')
    observer=Observer()
    out=run/'probes'
    out.mkdir()
    begin=time.monotonic()
    for i,((sha,viewer),targets) in enumerate(sorted(requests.items()),1):
        data=(av/'cohort/marked'/(sha+'.png')).read_bytes()
        require(digest(data)==sha,'marked image')
        rgb=np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))
        record=measure(observer,rgb,raw[sha],viewer,targets)
        save(out/(sha+'.json'),record)
        if i%5==0:
            print(i,round(time.monotonic()-begin,2),flush=True)
    save(run/'probe_manifest.json',dict(input=seal['input'],initial=filehash(initial),revisions=seal['revisions'],
        code=filehash(Path(__file__)),files={p.name:filehash(p) for p in sorted(out.glob('*.json'))}))


if __name__=='__main__':
    collect(*map(Path,sys.argv[1:]))
