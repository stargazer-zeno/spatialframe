"""Detect requested 3DSR and HSSD entities without labels. Usage: S3A_RUN NEW_OUT.

Verify pinned Grounding DINO and image payloads. Emit all top candidates and
scores per unique (RGB file digest, sorted entity set), plus task map, CPU
timings and seal. Partition disjoint requests over five CPU workers.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import io
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image

from mirrorframe.scene_queries_v4 import parse
from mirrorframe.verification_v4 import iou
from v4_s3_population import ASSETS, checked, write
from v4_s3_assets import sha
from v4_s3_replay import SCOPE_SHA, inputs

DETECTOR = Path(os.environ.get('SPATIALFRAME_DETECTOR', '/root/nas/model/grounding-dino-tiny-a2bb814d'))
PIN = 'e4a070c81bffb829a3b9ead0938493fd33c1b389f0674e1859138c02afaede76'
WORKERS = 5
THREADS = 5
LONG = 480
SHORT = 352


def plan(scope):
    index, questions = (inputs(scope, name) for name in ('index.json', 'questions.json'))
    tasks, mapping = {}, {}
    for uid, meta in index.items():
        if meta['dataset'] not in ('3DSRBench', 'HSSD'):
            continue
        row = questions[uid]
        req = parse(row['question'], frozenset(row['options']))
        asset, = meta['assets']
        key = sha256(json.dumps([asset['image_sha256'], req.vocabulary]).encode()).hexdigest()
        tasks[key] = (asset, req.vocabulary)
        mapping[uid] = dict(observation=key, query=asdict(req))
    if len(mapping) != 6823 or len(tasks) != 5418:
        raise ValueError('scope mismatch')
    return tasks, mapping


def caption(nouns):
    text, spans = '', []
    for name in nouns:
        term = ' '.join(re.sub(r'[.?!]', ' ', name).split())
        if not term:
            raise ValueError(name)
        spans.append((len(text), len(text)+len(term)))
        text += term+'. '
    return text.rstrip(), spans


def select(boxes, scores):
    found = []
    for j in np.argsort(-scores, kind='stable'):
        if scores[j] < .08:
            break
        box = boxes[j].tolist()
        if min(box[2]-box[0], box[3]-box[1]) < 2:
            continue
        if any(iou(box, d['box']) >= .65 for d in found):
            continue
        found.append(dict(score=float(scores[j]), box=box))
        if len(found) == 3:
            break
    return found


def load(asset):
    digest = asset['image_sha256']
    with Image.open(io.BytesIO(checked(ASSETS/asset['image'], digest))) as im:
        return im.convert('RGB')


def detect(image, nouns, proc, model):
    w, h = image.size
    scale = min(SHORT/min(w, h), LONG/max(w, h))
    dims = [max(64, round(s*scale/32)*32) for s in (w,h)]
    prompt, spans = caption(nouns)
    rgb = image.resize(dims, Image.Resampling.BILINEAR)
    inputs = proc(images=rgb, text=prompt, return_tensors='pt', do_resize=False)
    tokens = proc.tokenizer(prompt, return_offsets_mapping=True)
    if tokens.input_ids != inputs.input_ids[0].tolist() or len(tokens.input_ids) > 256:
        raise ValueError('token mismatch')
    out = model(**inputs)
    p = out.logits[0].sigmoid().numpy()
    xywh = out.pred_boxes[0].numpy()
    if not np.isfinite(xywh).all() or not np.isfinite(p).all():
        raise ValueError('nonfinite')
    center, radius = xywh[:, :2], xywh[:, 2:]/2
    boxes = np.clip(np.concatenate([center-radius, center+radius], axis=1), 0, 1)*[w,h,w,h]
    detections = {}
    for name, (start, end) in zip(nouns, spans, strict=True):
        cols = [j for j,(a,b) in enumerate(tokens.offset_mapping) if b > start and a < end]
        if not cols:
            raise ValueError('no entity tokens')
        detections[name] = select(boxes, p[:, cols].max(1))
    return dict(size=[w,h], resized=dims, detections=detections)


def worker(shard, items, out):
    cpu = list(range(THREADS*shard, THREADS*(shard+1)))
    os.sched_setaffinity(0, cpu)
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261222)
    start = time.perf_counter()
    proc = AutoProcessor.from_pretrained(DETECTOR, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR, local_files_only=True).eval()
    name = f'detections-{shard}.jsonl'
    with torch.inference_mode(), (out/name).open('x') as f:
        for n,(key,(asset, nouns)) in enumerate(items, 1):
            tick = time.perf_counter()
            obs = detect(load(asset), nouns, proc, model)
            obs.update(key=key, seconds=time.perf_counter()-tick)
            f.write(json.dumps(obs, sort_keys=True, allow_nan=False)+'\n')
            f.flush()
            if n in (1, 10) or n % 100 == 0:
                print('shard', shard, os.getpid(), n, len(items), round(time.perf_counter()-start, 2), flush=True)
    return name, sha(out/name)


def execute(scope, out):
    import importlib.metadata as metadata
    out.mkdir(parents=True)
    tasks, mapping = plan(scope)
    receipt = os.environ.get('SPATIALFRAME_DETECTOR_MANIFEST')
    manifest = json.loads(checked(Path(receipt) if receipt else DETECTOR/'download_manifest.json', PIN))
    for f in manifest['files']:
        if sha(DETECTOR/f['file']) != f['sha256']:
            raise ValueError('detector drift')
    src = (Path(__file__),Path('src/mirrorframe/scene_queries_v4.py'),Path('src/mirrorframe/verification_v4.py'))
    code = {p.name: sha(p) for p in src}
    cfg = dict(scope=SCOPE_SHA, detector=PIN, workers=WORKERS, threads=THREADS, code=code,
               long=LONG, short=SHORT, n=len(tasks), questions=len(mapping), evidence_verified=False,
               versions={k:metadata.version(k) for k in ('torch','transformers','numpy','Pillow')})
    pin = write(out/'protocol.json', cfg)
    files = {'mapping.json':write(out/'mapping.json',mapping)}
    for name in ('CUDA_VISIBLE_DEVICES','TOKENIZERS_PARALLELISM','HF_HUB_OFFLINE','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[name] = {'CUDA_VISIBLE_DEVICES':'', 'TOKENIZERS_PARALLELISM':'false',
                            'HF_HUB_OFFLINE':'1'}.get(name,str(THREADS))
    start = time.perf_counter()
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(worker,j,sorted(tasks.items())[j::WORKERS],out) for j in range(WORKERS)]
        for job in jobs:
            name, digest = job.result()
            files[name] = digest
    if code != {p.name: sha(p) for p in src}:
        raise ValueError('source changed')
    print(write(out/'seal.json', dict(protocol=pin, files=files, elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    execute(*map(Path, sys.argv[1:]))
