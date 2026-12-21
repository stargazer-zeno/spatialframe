"""Measure fresh two-phrase localization and mirrored direction on 3DSR.

Usage: RUN [WORKERS]. Generate a CPU observation bank for the full eligible
population from verified images and public queries. One DINO pass for competing
pairs, one OA pass for the leading observer. No gold or task fields.
"""
from concurrent.futures import ProcessPoolExecutor
import io
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

from PIL import Image,ImageOps
import torch

from v4_av2_dev import Observer
from v4_s1_history import digest
from v4_s1_packet import read,save,dumps
from v4_s1_verify import filehash,require

ASSETS=Path('/root/nas/datasets/spatial_benchmarks_v3/v1')
ENGINE=None


def initialize():
    global ENGINE
    os.environ['TOKENIZERS_PARALLELISM']='false'
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    ENGINE=Observer()


@torch.inference_mode()
def redetect(engine,image,ref,target):
    text=ref+'. '+target+'.'
    processor=engine.processor
    inputs=processor(images=image,text=text,return_tensors='pt',
                     size={'shortest_edge':320,'longest_edge':448})
    tokens=inputs.input_ids[0].tolist()
    a=processor.tokenizer(ref+'.',add_special_tokens=False)['input_ids']
    b=processor.tokenizer(target+'.',add_special_tokens=False)['input_ids']
    require(tokens[1:-1]==a+b and min(len(a),len(b))>1,'unaligned phrase tokens')
    output=engine.detector(**inputs)
    logits=output.logits[0].sigmoid()
    boxes=output.pred_boxes[0]
    xy=boxes[:,:2]*torch.tensor(image.size)
    wh=boxes[:,2:]*torch.tensor(image.size)
    corners=torch.cat([xy-wh/2,xy+wh/2],dim=1)
    result=[]
    for start,n in [(1,len(a)-1),(1+len(a),len(b)-1)]:
        score=logits[:,start:start+n].max(dim=1).values
        result.append([dict(box=corners[i].tolist(),score=float(score[i]))
                       for i in score.topk(20).indices.tolist() if float(score[i])>=.05])
    return result


def measure(r):
    if not r['pairs']:
        return dict(id=r['id'],joint=None,mirror=None,det_sec=0.,oa_sec=0.)
    data=(ASSETS/r['image']).read_bytes()
    require(digest(data)==r['sha'],'bad source image')
    image=Image.open(io.BytesIO(data)).convert('RGB')
    joint=None
    elapsed=0.
    if len(r['pairs'])>1:
        start=time.monotonic()
        joint=redetect(ENGINE,image,r['ref'],r['target'])
        elapsed=time.monotonic()-start
    box=r['objects'][str(r['pairs'][0][0])]['box']
    start=time.monotonic()
    oa=ENGINE.oa(ImageOps.mirror(image.crop(box)))
    return dict(id=r['id'],joint=joint,mirror=oa,det_sec=elapsed,oa_sec=time.monotonic()-start)


def run(folder,workers):
    path=folder/'queries.json'
    rows=read(path)
    require(len(rows)==915,'unexpected population')
    start=time.monotonic()
    with ProcessPoolExecutor(workers,mp_context=mp.get_context('spawn'),initializer=initialize) as pool:
        with (folder/'views.jsonl').open('x') as f:
            for i,item in enumerate(pool.map(measure,rows),1):
                print(dumps(item),file=f,flush=True)
                if i%50==0:
                    print(i,round(time.monotonic()-start,1),flush=True)
    save(folder/'views_seal.json',dict(workers=workers,source=filehash(Path(__file__)),
        inputs=filehash(path),observations=filehash(folder/'views.jsonl'),seconds=time.monotonic()-start))


if __name__=='__main__':
    run(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 4)
