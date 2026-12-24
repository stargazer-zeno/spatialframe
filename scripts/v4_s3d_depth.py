"""Extract S3d relative inverse depth on CPU. Usage: S3A_RUN NEW_OUT [--fetch].

Verify Depth Anything V2 Small and hash every image. Emit an indexed archive
of variable-size float16 maps, a timing trace and a seal for score replay.
Only public query tasks needing depth request a map.
"""
from argparse import ArgumentParser
from collections import defaultdict
import io
import json
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from v3_s0_fetch import download
from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import SCOPE_SHA
from v4_s3d_detect import plan, load

ROOT = Path(os.environ.get('SPATIALFRAME_REL_DEPTH', '/root/nas/model/depth-anything-v2-small-5426e4f0'))
REVISION = '5426e4f0f36572d16453bbda7a8389317b1bef99'
MODEL = 'depth-anything/Depth-Anything-V2-Small-hf'
FILES = {
    'config.json': (950, 'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75'),
    'model.safetensors': (99173660, '3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70'),
    'preprocessor_config.json': (775, 'd41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84')
}
NEED_DEPTH = {'depth','height','distance','facing','near','front','lateral','side'}
BATCH = 6


def weights(fetch):
    if fetch:
        ROOT.mkdir(exist_ok=True)
    for name,(size,digest) in FILES.items():
        dst = ROOT/name
        src = dst
        if not dst.exists() and fetch:
            src = ROOT/(name+'.part')
            download(f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}?download=true',src,size)
        if src.stat().st_size != size or sha(src) != digest:
            raise ValueError('weight mismatch')
        if src != dst:
            src.rename(dst)


def dimensions(size):
    scale = min(322/min(size), 420/max(size))
    return tuple(max(56, round(scale*v/14)*14) for v in size)


def wanted(tasks, mapping):
    keys = {r['observation'] for r in mapping.values() if r['query']['task'] in NEED_DEPTH}
    return {tasks[k][0]['image_sha256']:tasks[k][0] for k in sorted(keys)}


def execute(scope, out, fetch):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    weights(fetch)
    torch.manual_seed(20261222)
    torch.set_num_threads(6)
    assets = wanted(*plan(scope))
    out.mkdir(parents=True)
    src = [Path(__file__),Path('scripts/v4_s3d_detect.py'),Path('src/mirrorframe/scene_queries_v4.py')]
    code = {p.name:sha(p) for p in src}
    pin = write(out/'protocol.json',dict(revision=REVISION, model=MODEL, files=FILES,
            code=code, scope=SCOPE_SHA, n=len(assets), batch=BATCH, evidence_verified=False))
    print('depth inputs',len(assets),flush=True)
    proc = AutoImageProcessor.from_pretrained(ROOT,local_files_only=True)
    net = AutoModelForDepthEstimation.from_pretrained(ROOT,local_files_only=True).eval()
    start = time.perf_counter()
    by_size = defaultdict(list)
    for key in sorted(assets):
        from v4_s3_population import ASSETS
        with Image.open(ASSETS/assets[key]['image']) as im:
            by_size[dimensions(im.size)].append(key)
    batches = []
    n = 0
    with torch.inference_mode(), ZipFile(out/'maps.zip','x') as z:
        for shape,keys in sorted(by_size.items()):
            for offset in range(0,len(keys),BATCH):
                block = keys[offset:offset+BATCH]
                images = [load(assets[k]).resize(shape, Image.Resampling.BICUBIC) for k in block]
                tick = time.perf_counter()
                result = net(**proc(images=images,do_resize=False,return_tensors='pt'))
                values = result.predicted_depth.numpy().astype(np.float16)
                batches.append([len(block), time.perf_counter()-tick])
                if (not np.isfinite(values).all() or values.shape != (len(block), *shape[::-1])
                        or values.min() < 0 or (values.max(axis=(1,2)) <= 0).any()):
                    raise ValueError('invalid predicted disparity')
                for key,array in zip(block,values,strict=True):
                    buf = io.BytesIO()
                    np.save(buf,array,allow_pickle=False)
                    z.writestr(key+'.npy',buf.getvalue())
                n += len(block)
                if n % 200 < len(block):
                    print('depth',n,len(assets),round(time.perf_counter()-start,2),flush=True)
    if code != {p.name:sha(p) for p in src} or n != len(assets):
        raise ValueError('run drift')
    files = {'maps.zip':sha(out/'maps.zip'),'batches.json':write(out/'batches.json',batches)}
    print(write(out/'seal.json',dict(protocol=pin,files=files,elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scope',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--fetch',action='store_true')
    execute(**vars(parser.parse_args()))
