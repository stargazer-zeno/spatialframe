"""MirrorQA landmark and local CLIP baselines. Usage: S3A_RUN POSE NEW_OUT.

Consume sealed poses and the two corresponding images. Score predicted
patches against raw question text, then output semantic body/screen decisions
and per-query evidence. No answers, source categories or prior logits.
"""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from PIL import ImageOps
import torch

from mirrorframe.body_geometry_v4 import parse, swap, candidates, patch_box, decide, region
from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3d_detect import load
from v4_s3d_patch_assets import BASE, verify as weights
from v4_s3d_pose import VIEWS
from v4_s3d_verify import verify, records

METHODS = ('hybrid','screen','geometry','patch','confidence')
BLOCK = 6


def validated(q, view, obs):
    text = q['question'] if view=='native' else swap(q['question'])
    req = parse(text,frozenset(q['options']))
    if asdict(req) != obs['query'] or region(req,obs['size']) != obs['roi']:
        raise ValueError('request mismatch')
    if candidates(req,obs['landmarks'],obs['size']) != obs['candidates']:
        raise ValueError('landmark mismatch')
    return req


def models():
    from transformers import CLIPModel, CLIPProcessor
    from safetensors import safe_open
    processor = CLIPProcessor.from_pretrained(BASE,local_files_only=True)
    model,info = CLIPModel.from_pretrained(BASE,local_files_only=True,output_loading_info=True)
    # The historical checkpoint serializes non-persistent integer buffers.
    if any(info.get(k) for k in ('missing_keys','mismatched_keys','error_msgs')):
        raise ValueError('incomplete CLIP checkpoint')
    with safe_open(BASE/'model.safetensors',framework='pt',device='cpu') as files:
        for name in info.get('unexpected_keys',[]):
            if name not in ('text_model.embeddings.position_ids','vision_model.embeddings.position_ids'):
                raise ValueError('unknown extra weights')
            if not torch.equal(files.get_tensor(name),model.get_buffer(name)):
                raise ValueError('position buffer mismatch')
    return processor,model.eval()


def infer(uids, poses, index, questions, proc, net):
    patches, texts, rows, locations = [],[],[],[]
    for uid in uids:
        im = load(index[uid]['assets'][0])
        for v in VIEWS:
            obs = poses[uid][v]
            req = validated(questions[uid],v,obs)
            if list(im.size) != obs['size']:
                raise ValueError('wrong image size')
            img = im if v=='native' else ImageOps.mirror(im)
            texts.append(req.text)
            items = []
            for c in obs['candidates']:
                rect = patch_box(req,c,img.size)
                items.append(dict(**c,patch=rect))
                locations.append((len(rows),items[-1]))
                patches.append(img.crop(rect))
            rows.append((uid,v,req,items,img.size))
    if patches:
        tokens = proc(text=texts,images=patches,padding=True,return_tensors='pt')
        scores = net(**tokens).logits_per_image
        if scores.shape != (len(patches),len(texts)) or not torch.isfinite(scores).all():
            raise ValueError('invalid patch scores')
        for j,(column,obj) in enumerate(locations):
            obj['similarity'] = float(scores[j,column])
    result = {i:dict(uid=i) for i in uids}
    for uid,v,req,items,size in rows:
        predictions = {m:decide(req,items,size,m) for m in METHODS}
        result[uid][v] = dict(predictions=predictions,items=items)
    return result


def execute(scope,pose,out):
    start = time.perf_counter()
    status = verify(pose,['pose.jsonl'])
    index,questions = (inputs(scope,name) for name in ('index.json','questions.json'))
    ids = sorted(i for i,r in index.items() if r['dataset']=='MirrorQA')
    poses = records(pose/'pose.jsonl',ids)
    out.mkdir(parents=True)
    src = [Path(__file__),Path('src/mirrorframe/body_geometry_v4.py'),
           *[Path('scripts/v4_s3d_'+n+'.py') for n in ('pose','patch_assets','verify')]]
    code = {p.name:sha(p) for p in src}
    pin = write(out/'protocol.json',dict(pose=status['sha256'],scope=SCOPE_SHA,code=code,
               clip=weights(),methods=METHODS,block=BLOCK,n=len(ids),evidence_verified=False))
    torch.manual_seed(20261222)
    proc,net = models()
    print('ready',time.perf_counter()-start,flush=True)
    timings = []
    with torch.inference_mode(), (out/'patch.jsonl').open('x') as f:
        for k in range(0,len(ids),BLOCK):
            batch = ids[k:k+BLOCK]
            tick = time.perf_counter()
            result = infer(batch,poses,index,questions,proc,net)
            timings.append(time.perf_counter()-tick)
            for uid in batch:
                f.write(json.dumps(result[uid],sort_keys=True,allow_nan=False)+'\n')
            if k%120==0:
                print(k+len(batch),round(sum(timings),2),flush=True)
    if code != {p.name:sha(p) for p in src}:
        raise ValueError('source drift')
    files = {'patch.jsonl':sha(out/'patch.jsonl'),'batches.json':write(out/'batches.json',timings)}
    print(write(out/'seal.json',dict(protocol=pin,files=files,elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    execute(*map(Path,sys.argv[1:]))
