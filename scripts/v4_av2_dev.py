"""Run a blinded CPU Grounding DINO + Orient Anything AV2 development pilot.

Run with RUN. Strictly uses the marked development images and single questions.
Records detections, OA and geometric decisions without opening any private labels.
"""
import io
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch

from mirrorframe.av2_input_v4 import assign, predict, rings
from mirrorframe.orient_3d_local import Orient3DEstimator
from v4_s1_history import digest
from v4_s1_packet import read, save
from v4_s1_verify import filehash, require

MODEL=Path('/root/nas/model')
DINO=MODEL/'grounding-dino-tiny-a2bb814d'
OA=MODEL/'orient_anything'


def verify_weights():
    d=read(DINO/'download_manifest.json')
    o=read(OA/'symguard_snapshot.json')
    require(d['revision']=='a2bb814dd30d776dcf7e30523b00659f4f141c71' and
            o['revision']=='ecfa089828d9fab521d47133bedbdbfdef151cd4','unexpected weights')
    for item in d['files']:
        require(filehash(DINO/item['file'])==item['sha256'],item['file'])
    for name,sha in o['files'].items():
        require(filehash(OA/name)==sha,name)
    return dict(detector=d['revision'],orientation=o['revision'])


class Observer:
    def __init__(self):
        from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
        self.processor=AutoProcessor.from_pretrained(DINO,local_files_only=True)
        self.detector=AutoModelForZeroShotObjectDetection.from_pretrained(DINO,local_files_only=True).eval()
        self.oa=Orient3DEstimator()
        self.cache={}

    @torch.inference_mode()
    def __call__(self,rgb,viewer):
        key=digest(rgb.tobytes())+'-'+viewer
        if key in self.cache:
            return self.cache[key]
        started=time.monotonic()
        marks=rings(rgb)
        if marks is None:
            return None
        # Erase all three rings from the public image before invoking visual tools.
        mask=np.zeros(rgb.shape[:2],np.uint8)
        for pt in marks.values():
            cv2.circle(mask,tuple(map(round,pt)),21,255,thickness=-1)
        image=Image.fromarray(cv2.inpaint(rgb,mask,3,cv2.INPAINT_TELEA))
        inputs=self.processor(images=image,text='car.',return_tensors='pt')
        result=self.processor.post_process_grounded_object_detection(
            self.detector(**inputs),inputs.input_ids,threshold=.2,text_threshold=.2,
            target_sizes=[image.size[::-1]])[0]
        dets=[dict(box=b,score=p) for b,p in zip(result['boxes'].tolist(),result['scores'].tolist())]
        match={name:assign(point,dets) for name,point in marks.items()}
        yaw=None
        orientation=None
        if match[viewer] is not None:
            a,b,c,d=dets[match[viewer]]['box']
            side=max(c-a,d-b)*.56
            mid=(a+c)/2,(b+d)/2
            crop=image.crop((mid[0]-side,mid[1]-side,mid[0]+side,mid[1]+side))
            orientation=self.oa(crop)
            yaw=math.radians(orientation['azimuth_deg'])
        obs=dict(size=list(image.size),rings=marks,dets=dets,match=match,yaw=yaw,oa=orientation,
                 duration=time.monotonic()-started)
        self.cache[key]=obs
        return obs


def run_dev(run):
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    revisions=verify_weights()
    cohort=run/'cohort'
    name='dev.public.json'
    require(filehash(cohort/name)==read(cohort/'manifest.json')['files'][name],'changed public split')
    rows=read(cohort/name)
    require(len(rows)==240,'wrong scope')
    observer=Observer()
    predictions={}
    obs={}
    directory=run/'dev'
    directory.mkdir()
    for i,row in enumerate(sorted(rows,key=lambda r:r['image_sha256'])):
        sha=row['image_sha256']
        if sha not in obs:
            data=(cohort/'marked'/(sha+'.png')).read_bytes()
            require(digest(data)==sha,'bad image')
            rgb=np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))
        def capture(pixels,viewer):
            o=observer(pixels,viewer)
            if sha in obs and obs[sha] is not o:
                raise ValueError('viewer changed within pilot')
            obs[sha]=o
            return o
        predictions[row['id']]=predict(pixels=rgb,question=row['question'],options=row['options'],observe=capture)
        if i%20==19:
            print(i+1,'questions',len(obs),'images',sum(o['duration'] for o in obs.values() if o),flush=True)
    save(directory/'observations.json',obs)
    save(directory/'predictions.json',predictions)
    save(directory/'manifest.json',dict(revisions=revisions,images=len(obs),questions=len(predictions),
        files={p.name:filehash(p) for p in directory.glob('*.json')},input=filehash(cohort/name),
        source={k:filehash(Path(k)) for k in ['scripts/v4_av2_dev.py','src/mirrorframe/av2_input_v4.py',
                                             'src/mirrorframe/orient_3d_local.py']}))


if __name__=='__main__':
    run_dev(Path(sys.argv[1]))
