"""Execute the S3c ground-plane agent on all specified-view COMFORT questions.

Usage: S3A_SCOPE MODEL_ROOT NEW_OUTPUT. No labels are opened. Emit sealed
observations, semantic answers, tool usage and CPU batch timings. Identical
RGB file and noun requests share observations, never predictions.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import torch

from mirrorframe.plane_tools_v4 import parse, observe, crop_bounds, decide
from v4_s3_assets import sha
from v4_s3_population import ASSETS, checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3b_runtime import sources, orientation, DINO_PIN, WEIGHTS, DINO

POLICIES = ('continuous', 'camera_only', 'reverse', 'side_only', 'image_centers', 'center_prior')
BATCH = 16


def plan(scope):
    index, questions = (inputs(scope, name) for name in ('index.json', 'questions.json'))
    tasks = defaultdict(list)
    paths = {}
    for uid, row in index.items():
        if row['dataset'] != 'COMFORT':
            continue
        asset, = row['assets']
        key = asset['image_sha256']
        req = parse(questions[uid]['question'])
        tasks[key].append((uid, req))
        paths[key] = ASSETS/asset['image']
    if len(tasks) != 3600 or sum(map(len, tasks.values())) != 9360:
        raise ValueError('scope mismatch')
    return tasks, paths


def localize(path, digest, requests):
    nouns = {(q.target, q.anchor) for _, q in requests}
    if len(nouns) != 1:
        raise ValueError('image shared between distinct noun pairs')
    with Image.open(io.BytesIO(checked(path, digest))) as f:
        rgb = f.convert('RGB')
    start = time.perf_counter()
    obs = observe(np.asarray(rgb), *nouns.pop())
    crop = None
    if obs['anchor'] and any('orientation' in q.tools for _, q in requests):
        crop = rgb.crop(crop_bounds(obs['anchor']))
    obs['localization_seconds'] = time.perf_counter()-start
    return obs, crop


def predict_angles(model, crops):
    features = model.orientation_processor(images=crops, return_tensors='pt')
    result = model.orientation_model(features)
    if result.shape != (len(crops), 722) or not torch.isfinite(result).all():
        raise ValueError('invalid orientation output')
    az = result[:, :360].argmax(1)
    polar = result[:, 360:540].argmax(1)-90
    return torch.stack([az, polar], dim=1).tolist()


def infer(root, tasks, paths, out):
    obs, crops = {}, {}
    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        keys = sorted(tasks)
        def worker(k):
            return localize(paths[k], k, tasks[k])
        for key, (item, crop) in zip(keys, pool.map(worker, keys), strict=True):
            obs[key] = item
            if crop is not None:
                crops[key] = crop
    localization_wall = time.perf_counter()-start
    print('observations', len(obs), 'crops', len(crops), 'seconds', localization_wall, flush=True)
    print('missing', Counter(k for item in obs.values() for k in ('ball','anchor','person')
                             if not item[k]), flush=True)
    start = time.perf_counter()
    manifest = json.loads(checked(DINO/'symguard_snapshot.json', DINO_PIN))
    for name in ('preprocessor_config.json', 'config.json'):
        checked(DINO/name, manifest['files'][name])
    # The OA state dict replaces the entire DINOv2 backbone with strict loading.
    name = 'dino_weight.pt'
    if sha(root/name) != WEIGHTS[name][1]:
        raise ValueError('OA weight drift')
    keys = sorted(crops)
    timings = []
    with sources(root), torch.inference_mode():
        model = orientation(root, 'cpu', {'orientation': SimpleNamespace()})
        load_seconds = time.perf_counter()-start
        print('loaded', load_seconds, flush=True)
        for offset in range(0, len(keys), BATCH):
            batch = keys[offset:offset+BATCH]
            start = time.perf_counter()
            values = predict_angles(model, [crops[k] for k in batch])
            elapsed = time.perf_counter()-start
            timings.append(elapsed)
            for k, value in zip(batch, values, strict=True):
                obs[k]['angles'] = value
            if offset % 160 == 0:
                print(offset+len(batch), len(keys), sum(timings), flush=True)
    receipts = {}
    receipts['observations.json'] = write(out/'observations.json', obs)
    decisions = {}
    start = time.perf_counter()
    for key, group in tasks.items():
        for uid, req in group:
            decisions[uid] = dict(tools=req.tools, predictions={p: decide(req, obs[key], p) for p in POLICIES})
    decision_seconds = time.perf_counter()-start
    receipts['predictions.json'] = write(out/'predictions.json', decisions)
    stats = dict(localization_wall_seconds=localization_wall, model_load_seconds=load_seconds,
                 orientation_batch_seconds=timings, decision_seconds=decision_seconds,
                 cpu_threads=torch.get_num_threads(), batch=BATCH, crops=len(keys))
    receipts['times.json'] = write(out/'times.json', stats)
    return receipts


def execute(scope, root, out):
    out.mkdir(parents=True)
    cv2.setNumThreads(1)
    np.random.seed(20261222)
    torch.manual_seed(20261222)
    tasks, paths = plan(scope)
    src = [Path(__file__), Path('src/mirrorframe/plane_tools_v4.py'), Path('scripts/v4_s3b_runtime.py')]
    code = {p.name: sha(p) for p in src}
    protocol = dict(scope=SCOPE_SHA, n=9360, images=3600, code=code, policies=POLICIES,
                    oa=WEIGHTS['dino_weight.pt'][1], backbone=DINO_PIN, batch=BATCH,
                    evidence_verified=False)
    pin = write(out/'protocol.json', protocol)
    start = time.perf_counter()
    files = infer(root, tasks, paths, out)
    if code != {p.name: sha(p) for p in src}:
        raise ValueError('source changed')
    print(write(out/'seal.json', dict(protocol=pin, files=files, elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    execute(*map(Path, sys.argv[1:]))
