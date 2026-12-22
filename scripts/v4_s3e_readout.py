"""Measure final-pixel and frozen CLIP controls. Usage: S3A_RUN S3D_RUN NEW_OUT.

Check pinned releases of the RGB archives. All model calls are stateless.
Only the photo captions see the parsed question. Never load earlier answers
or saved renderer coordinates here. Write traces, batch times and hashes.
"""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import torch
from PIL import Image
from mirrorframe.canvas_pixels_v4 import read,variants,captions,VARIANTS
from v4_s3_assets import sha
from v4_s3_population import ASSETS,checked,write
from v4_s3_replay import SCOPE_SHA,inputs,parse
from v4_s3d_patch import models
from v4_s3d_patch_assets import verify

PINS={
 'layout':'e01d3d3b125636217bb9316aeb9e117bace2650fdc8b997ab6f2a102f643cc82',
 'reproject':'1d4d83a59aa275e378b588df558e1b2ef7c6faaa75b33016f478245a5ad43c6e',
 'canvas':'dd3659c2b7c35fc0b6ff774d7a7134e2e7e045d76665464d1a91128c43f4596a',
 'visual_v2':'90594ca7a0ad84e76452ccfb7686e27eaac64deba288dad2690c24045a891d6e'}
PLAN='cf6685b4995b12daafcb7d2b401cb9b5b683320f5c6b54eaee3f051557fe1b2e'
BATCH=24
PHOTOS=('raw','grid','boxes')
COUNTS=dict(raw=1029,grid=1029,boxes=991,**dict.fromkeys(VARIANTS,991))


def photo_captions(question):
    category,names=parse(question)
    viewer=names[0]
    if category=='facing':
        return tuple(f'The {viewer} is facing the {target}.' for target in names[1:])
    terms=('left of','right of') if category=='left_right' else ('in front of','behind')
    return tuple(f'From the perspective of the {viewer}, the {names[1]} is {pos} the {viewer}.'
                 for pos in terms)


def unpack(data):
    with Image.open(io.BytesIO(data)) as im:
        image=im.convert('RGB')
    image.info.clear()
    return image


def audit(scope,run):
    checked(Path('reports/v4_s3e_readout/protocol.md'),PLAN)
    parents={}
    for key,pin in PINS.items():
        base=(run if key=='canvas' else scope)/key
        seal=json.loads(checked(base/'seal.json',pin))
        expected=seal['files']['layouts.zip'] if key=='canvas' else seal['images']
        source=base/('overlays.zip' if key=='visual_v2' else 'layouts.zip')
        if sha(source)!=expected:
            raise ValueError('source image drift')
        parents[key]=seal
    visual=parents['visual_v2']
    if visual['scope']!=SCOPE_SHA or visual['source_layout']!=parents['reproject']:
        raise ValueError('scope drift')
    return json.loads(checked(scope/'visual_v2/jobs.json',visual['prompts']))


def photo_jobs(scope,jobs):
    prompts,index=(inputs(scope,k) for k in ('sympl_prompts.json','index.json'))
    if set(jobs)!={i for i in prompts if not index[i]['train_overlap']}:
        raise ValueError('unexpected population')
    with ZipFile(scope/'visual_v2/overlays.zip') as archive:
        for uid in sorted(jobs):
            asset,=index[uid]['assets']
            texts=photo_captions(prompts[uid])
            for mode in PHOTOS:
                if mode not in jobs[uid]:
                    continue
                data=checked(ASSETS/asset['image'],asset['image_sha256']) if mode=='raw' else archive.read(uid+'-'+mode+'.png')
                yield dict(uid=uid,mode=mode,source=sha256(data).hexdigest()),unpack(data),texts


def canvas_jobs(scope,run,jobs,stream):
    for key in ('layout','canvas','reproject'):
        base=run if key=='canvas' else scope
        with ZipFile(base/key/'layouts.zip') as archive:
            names=archive.namelist()
            if len(names)!=len(set(names)) or len(names)!=(1394 if key=='canvas' else 991):
                raise ValueError('duplicate or incomplete archive')
            if key!='canvas' and set(names)!={i+'.png' for i,r in jobs.items() if 'color' in r}:
                raise ValueError('different canvas membership')
            for name in sorted(names):
                image=unpack(archive.read(name))
                uid=name.removesuffix('.png')
                decision=read(image)
                row=dict(uid=uid,origin=key,rgb=sha256(image.tobytes()).hexdigest(),**decision)
                print(json.dumps(row,sort_keys=True),file=stream)
                if key=='reproject':
                    for mode,picture in zip(VARIANTS,variants(image),strict=True):
                        rec=dict(uid=uid,mode=mode,source=sha256(picture.tobytes()).hexdigest())
                        view=read(picture) if mode!='original' else decision
                        rec['local']=view['answer']
                        yield rec,picture,captions(view['two'])


def batch_eval(proc,net,batch):
    start=time.perf_counter()
    text=[t for _,_,pair in batch for t in pair]
    tokens=proc(images=[p for _,p,_ in batch],text=text,padding=True,return_tensors='pt')
    if tokens['input_ids'].size(1)>net.config.text_config.max_position_embeddings:
        raise ValueError('text too long')
    logits=net(**tokens).logits_per_image
    n=len(batch)
    if logits.shape!=(n,2*n) or not torch.isfinite(logits).all():
        raise ValueError('malformed scores')
    rows=[]
    for j,(item,_,pair) in enumerate(batch):
        scores=logits[j,2*j:2*j+2].tolist()
        rows.append(dict(item,scores=scores,text=sha256(json.dumps(pair).encode()).hexdigest()))
    return rows,time.perf_counter()-start


def execute(scope,run,out):
    start=time.perf_counter()
    out.mkdir(parents=True)
    torch.set_num_threads(8)
    torch.manual_seed(20261222)
    jobs=audit(scope,run)
    sources=[Path(__file__),Path('src/mirrorframe/canvas_pixels_v4.py')]
    sources.extend(Path('scripts')/k for k in ('v4_s3d_patch.py','v4_s3d_patch_assets.py','v4_s3_replay.py'))
    code={p.name:sha(p) for p in sources}
    import transformers
    protocol=write(out/'protocol.json',dict(scope=SCOPE_SHA,code=code,parents=PINS,plan=PLAN,
        weights=verify(),batch=BATCH,threads=torch.get_num_threads(),device='cpu',
        torch=torch.__version__,transformers=transformers.__version__,evidence_verified=False))
    proc,net=models()
    print('models loaded',round(time.perf_counter()-start,1),flush=True)
    counts=Counter()
    times=[]
    def evaluate(batch):
        rows,seconds=batch_eval(proc,net,batch)
        times.append(seconds)
        for row in rows:
            print(json.dumps(row,sort_keys=True,allow_nan=False),file=pred)
            counts[row['mode']]+=1
        if len(times)%25==1:
            pred.flush()
            print(dict(counts),round(time.perf_counter()-start,1),flush=True)
    with (out/'pixels.jsonl').open('x') as pixel,(out/'clip.jsonl').open('x') as pred,torch.inference_mode():
        for generator in (canvas_jobs(scope,run,jobs,pixel),photo_jobs(scope,jobs)):
            batch=[]
            for item in generator:
                batch.append(item)
                if len(batch)==BATCH:
                    evaluate(batch)
                    batch=[]
            if batch:
                evaluate(batch)
    if counts!=COUNTS or code!={p.name:sha(p) for p in sources}:
        raise ValueError('incomplete execution or source drift')
    files={k:sha(out/k) for k in ('pixels.jsonl','clip.jsonl')}
    files['batches.json']=write(out/'batches.json',times)
    print(write(out/'seal.json',dict(protocol=protocol,files=files,counts=counts,
               elapsed=time.perf_counter()-start)))


if __name__=='__main__':
    execute(*map(Path,sys.argv[1:]))
