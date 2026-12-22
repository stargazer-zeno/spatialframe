"""Matched SymPL projection on S3d scenes. Usage: S3A_RUN S3D_RUN W NEW_OUT.

Use sealed geometry only. Compare a ground-plane projection, the full 3D
orientation and the published raster partition. Save every rendered canvas
and semantic readout. No stored option positions, labels or paired answers.
"""
from collections import Counter
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from mirrorframe.scene_geometry_v4 import unproject,direction,replay
from mirrorframe.scene_queries_v4 import Scene
from v4_s3_assets import sha
from v4_s3_layout import analytic,render,load_kernels
from v4_s3_population import write
from v4_s3_replay import SCOPE_SHA
from v4_s3d_detect import plan
from v4_s3d_verify import verify,records

TYPES = dict(lateral='left_right',front='visibility',facing='facing')


def labels(q):
    if q.task=='lateral':
        return ('on the left','on the right')
    if q.task=='front':
        return ('in front of','behind')
    if q.task=='facing':
        return q.actors[1:]
    raise ValueError('unexpected task')


def geometry(q,scene):
    row = replay(q,scene)['joint']
    if row['reason']!='ok':
        return row,None
    obs = []
    for name,i in zip(q.actors,row['ranks'],strict=True):
        item = scene['detections'][name][i]
        point = unproject(item['box'],scene['size'],item['disparity'],scene['scale'],'joint')
        obs.append(dict(p=point.tolist()))
    angles = scene['detections'][q.actors[0]][row['ranks'][0]]['angles']
    obs[0]['oa'] = dict(zip(('azimuth_deg','polar_deg'),angles,strict=True))
    x,z = direction(angles,'joint')
    points = np.asarray([v['p'] for v in obs])*[1.,-1.,1.]
    check = analytic(TYPES[q.task],points,np.array([x,0.,z]))
    if check is None or labels(q)[check]!=row['answer']:
        raise ValueError('ground plane mismatch')
    return row,obs


def measure(k,q,scene):
    row,obs = geometry(q,scene)
    r = dict(task=q.task,ranks=row['ranks'],ground=row['answer'],continuous=None,partition=None,
             failure=None if obs else row['reason'])
    if not obs:
        return r,None
    result,image = render(k,TYPES[q.task],obs,max(scene['size']))
    for method in ('continuous','partition'):
        i = result.pop(method)
        r[method] = labels(q)[i] if i is not None else None
    return dict(r,**result),image


def run_all(scope,run,root,out):
    receipt = verify(run/'replay',['scenes.jsonl','predictions.jsonl'])
    tasks,mapping = plan(scope)
    scenes = records(run/'replay/scenes.jsonl',tasks,'key')
    k = load_kernels(root)
    out.mkdir(parents=True)
    code = {p.name:sha(p) for p in (Path(__file__),Path('scripts/v4_s3_layout.py'),
             Path('scripts/v4_s3_assets.py'),Path('src/mirrorframe/scene_geometry_v4.py'))}
    pin = write(out/'protocol.json',dict(scope=SCOPE_SHA,code=code,replay=receipt['sha256'],
               evidence_verified=False))
    traces = {}
    with ZipFile(out/'layouts.zip','x') as z:
        for uid,entry in sorted(mapping.items()):
            q = Scene(**entry['query'])
            if q.task not in TYPES:
                continue
            row,im = measure(k,q,scenes[entry['observation']])
            traces[uid] = row
            if im is not None:
                data = io.BytesIO()
                im.save(data,format='PNG')
                z.writestr(uid+'.png',data.getvalue())
    if len(traces)!=1419:
        raise ValueError('frame scope')
    print(Counter(r['failure'] for r in traces.values()))
    print(write(out/'seal.json',dict(protocol=pin,files={'layouts.zip':sha(out/'layouts.zip'),
           'traces.json':write(out/'traces.json',traces)})))


if __name__=='__main__':
    run_all(*map(Path,sys.argv[1:]))
