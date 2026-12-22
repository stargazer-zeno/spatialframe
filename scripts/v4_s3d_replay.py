"""Build and evaluate S3d scenes without labels. Usage: S3A_RUN S3D_RUN NEW_OUT.

Verify all finished sensor traces before matching crops to candidates, then
emit one compact scene per detection task and six policies per question.
"""
from collections import defaultdict
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

from mirrorframe.entity_binding_v4 import requested
from mirrorframe.scene_geometry_v4 import MODES, NEEDS, disparity, replay
from mirrorframe.scene_queries_v4 import Scene
from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import SCOPE_SHA, inputs
from v4_s3d_depth import NEED_DEPTH, wanted, dimensions
from v4_s3d_detect import WORKERS, PIN, plan
from v4_s3d_heading import bounds
from v4_s3d_verify import verify


def sensors(run):
    files = [f'detections-{j}.jsonl' for j in range(WORKERS)]+['mapping.json']
    result = {
        'detect':verify(run/'detect',files),
        'depth':verify(run/'depth',['maps.zip','batches.json']),
        'heading':verify(run/'heading',['angles.jsonl','batches.json'])
    }
    if (result['detect']['protocol']['detector'] != PIN or
            result['heading']['seal']['detector'] != result['detect']['sha256'] or NEED_DEPTH != NEEDS):
        raise ValueError('incompatible sensor runs')
    return result


def angle_bank(folder):
    result = {}
    with (folder/'angles.jsonl').open() as f:
        for row in map(json.loads,f):
            k = (row['key'],row['name'],row['rank'])
            az,polar = row['angles']
            if k in result or not (0 <= az < 360 and -90 <= polar < 90):
                raise ValueError('bad angle trace')
            result[k] = row
    return result


def combine(scene, queries, angles, field):
    key,det = scene['key'],scene['detections']
    for name,i in requested(queries,det):
        item = det[name][i]
        trace = angles.pop((key,name,i))
        if tuple(trace['bounds']) != bounds(item['box']):
            raise ValueError('orientation bound to wrong box')
        item['angles'] = trace['angles']
    scene['scale'] = None
    if field is not None:
        if (field.shape != dimensions(scene['size'])[::-1] or field.dtype != np.float16
                or not np.isfinite(field).all() or field.min() < 0):
            raise ValueError('invalid disparity field')
        scene['scale'] = float(np.median(field.astype(np.float32)))
        for group in det.values():
            for obj in group:
                obj['disparity'] = disparity(obj['box'],scene['size'],field)
    return scene


def join(tasks, mapping, run, out):
    queries = defaultdict(list)
    for v in mapping.values():
        queries[v['observation']].append(v['query'])
    assets = wanted(tasks,mapping)
    angles = angle_bank(run/'heading')
    n = len(angles)
    result = {}
    with ZipFile(run/'depth/maps.zip') as z, (out/'scenes.jsonl').open('x') as f:
        if sorted(z.namelist()) != sorted(k+'.npy' for k in assets):
            raise ValueError('map coverage')
        for j in range(WORKERS):
            with (run/f'detect/detections-{j}.jsonl').open() as stream:
                for key,row in zip(sorted(tasks)[j::WORKERS],map(json.loads,stream),strict=True):
                    asset,vocabulary = tasks[key]
                    if row['key'] != key or sorted(row['detections']) != list(vocabulary):
                        raise ValueError('detection coverage')
                    field = None
                    if any(q['task'] in NEEDS for q in queries[key]):
                        file = asset['image_sha256']+'.npy'
                        field = np.load(io.BytesIO(z.read(file)),allow_pickle=False)
                    result[key] = combine(row,queries[key],angles,field)
                    f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    if angles or set(result)!=set(tasks):
        raise ValueError('surplus sensors')
    return result,n


def execute(scope,run,out):
    start = time.perf_counter()
    provenance = sensors(run)
    tasks,mapping = plan(scope)
    if json.loads((run/'detect/mapping.json').read_bytes()) != json.loads(json.dumps(mapping)):
        raise ValueError('incorrect query-to-image link')
    questions = inputs(scope,'questions.json')
    out.mkdir(parents=True)
    src = [Path(__file__),Path('scripts/v4_s3d_verify.py'),
           *[Path('src/mirrorframe/'+k+'_v4.py') for k in ('scene_geometry','scene_queries','entity_binding','plane_tools')]]
    code = {p.name:sha(p) for p in src}
    pin = write(out/'protocol.json',dict(scope=SCOPE_SHA,code=code,modes=MODES,
             sensors={k:v['sha256'] for k,v in provenance.items()},evidence_verified=False))
    scenes,n = join(tasks,mapping,run,out)
    if n != provenance['heading']['seal']['n']:
        raise ValueError('angle count')
    with (out/'predictions.jsonl').open('x') as f:
        for uid,row in sorted(mapping.items()):
            answers = replay(Scene(**row['query']),scenes[row['observation']])
            opts = {' '.join(s.lower().split()) for s in questions[uid]['options']}
            if any(v['answer'] is not None and v['answer'] not in opts for v in answers.values()):
                raise ValueError('not an answer')
            entry = dict(uid=uid,key=row['observation'],answers=answers)
            f.write(json.dumps(entry,sort_keys=True,allow_nan=False)+'\n')
    if code != {p.name:sha(p) for p in src}:
        raise ValueError('source drift')
    files = {k:sha(out/k) for k in ('scenes.jsonl','predictions.jsonl')}
    print(write(out/'seal.json',dict(protocol=pin,files=files,elapsed=time.perf_counter()-start)))


if __name__ == '__main__':
    execute(*map(Path,sys.argv[1:]))
