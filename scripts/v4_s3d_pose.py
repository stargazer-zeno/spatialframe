"""Run MirrorQA geometry from raw RGB. Usage: S3A_RUN NEW_OUT.

No legacy part/category fields. Recompute poses on original and reflected
views with explicit observer side words swapped. Write landmark traces,
parsed requests, endpoint scoring components, timings and digests.
"""
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import cv2
import numpy as np
from PIL import ImageOps
import torch

from mirrorframe.body_geometry_v4 import candidates, parse, region, swap
from mirrorframe.animal_pose_local import AnimalPose
from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3d_detect import load

ROOT = Path(os.environ.get('SPATIALFRAME_MODEL_ROOT', '/root/nas/model'))
WEIGHTS = {
    'rtmw_pose/rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.onnx':
        '9a9bc17c13ff0a1e37507f45a037a21bc410cd08374b0e664c57d0080843aa58',
    'ap10k_animal_pose/hrnet_w32_ap10k_256x256-18aac840_20211029.pth':
        '18aac840eee49f190e1443d93c6c23784920d2fd90813a42d35c918ec23a36e9',
}
VIEWS = ('native','reflection')


def pose_models():
    import onnxruntime as ort
    from rtmlib import RTMPose
    rt, ap = (ROOT/k for k in WEIGHTS)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    original = ort.InferenceSession
    def limited(*args,**kwargs):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        kwargs['sess_options'] = opts
        return original(*args, **kwargs)
    with patch.object(ort,'InferenceSession',limited):
        human = RTMPose(str(rt),model_input_size=(192,256),to_openpose=False,backend='onnxruntime',device='cpu')
    return human, AnimalPose(ap,'cpu')


def observe(req, image, models):
    human, animal = models
    box = region(req,image.size)
    if req.species == 'human':
        xy,score = human(np.asarray(image)[:,:,::-1].copy(),bboxes=[box])
        pts = np.column_stack([xy[0],score[0]]).tolist()
    else:
        pts = animal.landmarks(image,box)
    return dict(query=asdict(req),size=image.size,roi=box,landmarks=pts,
                candidates=candidates(req,pts,image.size))


def execute(scope, out):
    out.mkdir(parents=True)
    for name,digest in WEIGHTS.items():
        if sha(ROOT/name) != digest:
            raise ValueError('weight drift')
    index,questions = (inputs(scope,k) for k in ('index.json','questions.json'))
    keys = sorted(i for i,m in index.items() if m['dataset']=='MirrorQA')
    if len(keys) != 1107:
        raise ValueError('scope')
    src = [Path(__file__),Path('src/mirrorframe/animal_pose_local.py'),
           Path('src/mirrorframe/body_geometry_v4.py'),Path('scripts/v4_s3d_detect.py')]
    code = {p.name:sha(p) for p in src}
    pin = write(out/'protocol.json',dict(weights=WEIGHTS,code=code,scope=SCOPE_SHA,
              n=len(keys),views=VIEWS,evidence_verified=False))
    start = time.perf_counter()
    models = pose_models()
    species = Counter()
    with (out/'pose.jsonl').open('x') as f:
        for j,uid in enumerate(keys,1):
            im = load(index[uid]['assets'][0])
            q = questions[uid]
            record = {'uid':uid}
            for v in VIEWS:
                native = v=='native'
                req = parse(q['question'] if native else swap(q['question']),frozenset(q['options']))
                tick = time.perf_counter()
                record[v] = observe(req,im if native else ImageOps.mirror(im),models)
                record[v]['seconds'] = time.perf_counter()-tick
            species[record['native']['query']['species']] += 1
            f.write(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
            if j==1 or j%100==0:
                f.flush()
                print(j,len(keys),round(time.perf_counter()-start,2),flush=True)
    if code != {p.name:sha(p) for p in src}:
        raise ValueError('source drift')
    print(species)
    print(write(out/'seal.json',dict(protocol=pin,files={'pose.jsonl':sha(out/'pose.jsonl')},
                                   elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    execute(*map(Path,sys.argv[1:]))
