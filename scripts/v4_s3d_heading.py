"""Measure S3d object orientations. Usage: S3A_RUN ROOT DETECT NEW_OUT [--pid PID].

Consume deterministic shard prefixes only while the detector process lives,
or read a sealed run. Derive square crops for both assignment policies. Seal
only after byte-for-byte validation of all completed detector files.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import time

import psutil
import torch

from mirrorframe.entity_binding_v4 import requested
from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_replay import SCOPE_SHA
from v4_s3b_runtime import sources, orientation, DINO_PIN, WEIGHTS, DINO
from v4_s3c_run import predict_angles
from v4_s3d_detect import plan, load, WORKERS

BATCH = 16


def bounds(box):
    x,y,r,b = box
    radius = max(2,round(.6*max(b-y,r-x)))
    u,v = round((x+r)/2),round((y+b)/2)
    return u-radius,v-radius,u+radius,v+radius


def read_rows(detect, keys, producer):
    """Consume in sorted order so the batch partition does not depend on timing."""
    names = [f'detections-{i}.jsonl' for i in range(WORKERS)]
    hashes = {name:sha256() for name in names}
    def live():
        if producer is None or not producer.is_running() or producer.status() == psutil.STATUS_ZOMBIE:
            raise ValueError('detector terminated without complete data')
        time.sleep(1)
    with ExitStack() as stack:
        files = [stack.enter_context((detect/name).open('rb')) for name in names]
        for j,key in enumerate(keys):
            idx = j%WORKERS
            f = files[idx]
            while True:
                offset = f.tell()
                line = f.readline()
                if line.endswith(b'\n'):
                    break
                f.seek(offset)
                live()
            hashes[names[idx]].update(line)
            row = json.loads(line)
            if row['key'] != key:
                raise ValueError('shard mismatch')
            yield row
    while not (detect/'seal.json').exists():
        live()
    seal = json.loads((detect/'seal.json').read_bytes())
    for name, digest in hashes.items():
        if digest.hexdigest() != seal['files'][name]:
            raise ValueError('unfinished or mutated detection shard')


def batches(tasks, mapping, detect, producer):
    queries = defaultdict(list)
    for row in mapping.values():
        queries[row['observation']].append(row['query'])
    batch = []
    for obs in read_rows(detect,sorted(tasks),producer):
        key = obs['key']
        requests = requested(queries[key],obs['detections'])
        if not requests:
            continue
        im = load(tasks[key][0])
        for name,rank in requests:
            box = bounds(obs['detections'][name][rank]['box'])
            batch.append((dict(key=key,name=name,rank=rank,bounds=box), im.crop(box)))
            if len(batch) == BATCH:
                yield batch
                batch = []
    if batch:
        yield batch


def execute(scope,root,detect,out,pid=None):
    producer = None
    if pid:
        producer = psutil.Process(pid)
        if not any(arg.endswith('v4_s3d_detect.py') for arg in producer.cmdline()):
            raise ValueError('producer PID mismatch')
    elif not (detect/'seal.json').exists():
        raise ValueError('unsealed run needs a live producer')
    out.mkdir(parents=True)
    start = time.perf_counter()
    tasks,mapping = plan(scope)
    if json.loads((detect/'mapping.json').read_bytes()) != json.loads(json.dumps(mapping)):
        raise ValueError('task map changed')
    torch.manual_seed(20261222)
    manifest = json.loads(checked(DINO/'symguard_snapshot.json', DINO_PIN))
    for name in ('preprocessor_config.json','config.json'):
        checked(DINO/name,manifest['files'][name])
    if sha(root/'dino_weight.pt') != WEIGHTS['dino_weight.pt'][1]:
        raise ValueError('weights')
    src = [Path(__file__),Path('src/mirrorframe/entity_binding_v4.py'),
           *[Path(f'scripts/v4_{name}.py') for name in ('s3b_runtime','s3c_run','s3d_detect')]]
    code = {p.name:sha(p) for p in src}
    pin = write(out/'protocol.json',dict(code=code,scope=SCOPE_SHA,torch_threads=torch.get_num_threads(),
            batch=BATCH,oa=WEIGHTS['dino_weight.pt'][1],backbone=DINO_PIN,evidence_verified=False))
    times = []
    n = 0
    with sources(root),torch.inference_mode(),(out/'angles.jsonl').open('x') as stream:
        model = orientation(root,'cpu',{'orientation': SimpleNamespace()})
        print('loaded',round(time.perf_counter()-start,2),flush=True)
        for batch in batches(tasks,mapping,detect,producer):
            tick = time.perf_counter()
            estimates = predict_angles(model,[v for _,v in batch])
            times.append(time.perf_counter()-tick)
            for (entry,_),value in zip(batch,estimates,strict=True):
                stream.write(json.dumps(dict(entry,angles=value),sort_keys=True)+'\n')
            stream.flush()
            n += len(batch)
            if len(times)%10 == 1:
                print(n,round(sum(times),2),round(time.perf_counter()-start,2),flush=True)
    if code != {p.name:sha(p) for p in src}:
        raise ValueError('source drift')
    files = {'angles.jsonl':sha(out/'angles.jsonl'), 'batches.json':write(out/'batches.json',times)}
    print(write(out/'seal.json',dict(protocol=pin,detector=sha(detect/'seal.json'),files=files,
                                   n=n,elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('scope','root','detect','out'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--pid',type=int)
    execute(**vars(parser.parse_args()))
