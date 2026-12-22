"""Post hoc CLIP input and logit checks. Usage: S3A_RUN PRED_DIR NEW_JSON.

Recreate all four image tensors and both caption sequences per canvas. Audit
preference changes without fitting weights. Report centered contrasts against
sealed readout targets as well as original labels, never as one-call results.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
from mirrorframe.canvas_pixels_v4 import captions,variants,VARIANTS,palette,BLUE
from v4_s3_assets import sha
from v4_s3_population import checked,write
from v4_s3_replay import inputs
from v4_s3_score import paired,SEED
from v4_s3d_patch_assets import BASE,verify as weights
from v4_s3d_verify import verify
from v4_s3e_readout import PINS,PLAN,unpack
from v4_s3e_score import choice


def contrast(values):
    a,r,e,b=values
    def pick(d):
        return int(d<0) if d!=0 else -1
    return dict(one=pick(a),two=pick(a-e),rotated_two=pick(r-b),four=pick((a-e)+(r-b)))


def summarize(ids,index,preds,targets):
    y=np.asarray([targets[i] for i in ids])
    groups=[index[i]['group'] for i in ids]
    a={k:np.asarray([preds[i][k] for i in ids]) for k in ('one','two','rotated_two','four')}
    return dict(n=len(ids),correct={k:int((v==y).sum()) for k,v in a.items()},
            invalid={k:int((v<0).sum()) for k,v in a.items()},
            both_orientations=int(((a['two']==y)&(a['rotated_two']==y)).sum()),
            delta={k:paired(groups,v,a['one'],y) for k,v in a.items() if k!='one'})


def execute(scope,folder,out):
    from transformers import CLIPProcessor
    import transformers
    torch.set_num_threads(4)
    receipt=verify(folder,['clip.jsonl','pixels.jsonl','batches.json'])
    p=receipt['protocol']
    if (p['plan']!=PLAN or p['parents']!=PINS or p['weights']!=weights()
            or p['transformers']!=transformers.__version__):
        raise ValueError('inputs changed')
    base=scope/'reproject'
    seal=json.loads(checked(base/'seal.json',PINS['reproject']))
    if sha(base/'layouts.zip')!=seal['images']:
        raise ValueError('canvas drift')
    proc=CLIPProcessor.from_pretrained(BASE,local_files_only=True)
    rows=defaultdict(dict)
    with (folder/'clip.jsonl').open() as f:
        for row in map(json.loads,f):
            i,v=row['uid'],row['mode']
            if v in VARIANTS:
                if v in rows[i]:
                    raise ValueError('duplicate')
                rows[i][v]=row
    by=defaultdict(list)
    preds,diffs,pixels={},{},{}
    with ZipFile(base/'layouts.zip') as z:
        if len(rows)!=991 or set(z.namelist())!={i+'.png' for i in rows}:
            raise ValueError('coverage')
        for i in sorted(rows):
            im=unpack(z.read(i+'.png'))
            two=BLUE in palette(im)
            pair=captions(two)
            pics=variants(im)
            x=proc(images=list(pics),text=list(pair),padding=True,return_tensors='pt')
            if torch.equal(x.input_ids[0],x.input_ids[1]):
                raise ValueError('identical caption tokenization')
            pixels[i]=int((x.pixel_values[0]!=x.pixel_values[2]).any(dim=0).sum())
            if not pixels[i] or torch.equal(x.pixel_values[1],x.pixel_values[3]):
                raise ValueError('processor erased intervention')
            values=[]
            for name,pic in zip(VARIANTS,pics,strict=True):
                item=rows[i][name]
                if (item['source']!=sha256(pic.tobytes()).hexdigest() or
                        item['text']!=sha256(json.dumps(pair).encode()).hexdigest()):
                    raise ValueError('input mismatch')
                a,b=item['scores']
                values.append(a-b)
            preds[i]=contrast(values)
            if preds[i]['one']!=choice(rows[i]['original']['scores']):
                raise ValueError('changed native preference')
            diffs[i]=values
            by['two' if two else 'one'].append(i)
            by['all'].append(i)
    traces=json.loads(checked(base/'traces.json',seal['traces']))
    index,gold=(inputs(scope,k) for k in ('index.json','gold.json'))
    ref={i:traces[i]['partition'] for i in preds}
    report={}
    for k,ids in by.items():
        a=np.array([diffs[i] for i in ids])
        delta=np.abs(a[:,0]-a[:,2])
        report[k]=dict(min_changed_pixels=min(pixels[i] for i in ids),
             changed_margin=int((delta!=0).sum()),median_abs_margin=float(np.median(abs(a[:,0]))),
             median_abs_delta=float(np.median(delta)),max_abs_delta=float(delta.max()),
             readout=summarize(ids,index,preds,ref),native=summarize(ids,index,preds,gold))
    print(write(out,dict(source=receipt['sha256'],report=report,post_hoc=True,seed=SEED,
           code=sha(Path(__file__)),evidence_verified=False)))


if __name__=='__main__':
    execute(*map(Path,sys.argv[1:]))
