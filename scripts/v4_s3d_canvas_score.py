"""Verify and score matched canvases. Usage: S3A_RUN S3D_RUN W CANVAS NEW_JSON.

Compare regenerated traces and pixel hashes before loading answers. Count
changes on shared predictions and paired successes on original/flip groups.
"""
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image

from mirrorframe.scene_queries_v4 import Scene
from v4_s3_assets import sha
from v4_s3_layout import load_kernels
from v4_s3_population import write
from v4_s3_replay import inputs,SCOPE_SHA
from v4_s3d_attribution import compare
from v4_s3d_canvas import measure,TYPES
from v4_s3d_detect import plan
from v4_s3d_scene_score import normalize,pair_ids,read_decisions
from v4_s3d_verify import verify,records


def verify_images(root,folder,run,scope,questions,pred):
    seal = verify(folder,['layouts.zip','traces.json'])
    if seal['protocol']['replay']!=sha(run/'replay/seal.json'):
        raise ValueError('replay drift')
    raw = json.loads((folder/'traces.json').read_bytes())
    tasks,mapping = plan(scope)
    scenes = records(run/'replay/scenes.jsonl',tasks,'key')
    k = load_kernels(root)
    if set(raw)!={uid for uid,e in mapping.items() if e['query']['task'] in TYPES}:
        raise ValueError('frame population')
    out = {}
    with ZipFile(folder/'layouts.zip') as z:
        if sorted(z.namelist())!=sorted(uid+'.png' for uid,r in raw.items() if not r['failure']):
            raise ValueError('render set')
        for uid,r in raw.items():
            entry = mapping[uid]
            obs = scenes[entry['observation']]
            trace,image = measure(k,Scene(**entry['query']),obs)
            if json.loads(json.dumps(trace))!=r:
                raise ValueError('changed scene or projection')
            if image is not None:
                with Image.open(io.BytesIO(z.read(uid+'.png'))) as saved:
                    if (saved.mode!='RGB' or saved.size!=(512,512) or
                            sha256(saved.tobytes()).hexdigest()!=r['rgb_sha256']):
                        raise ValueError('changed canvas pixels')
            names = [normalize(v) for v in questions[uid]['options']]
            row = {m:-1 if r[m] is None else names.index(r[m]) for m in ('continuous','partition','ground')}
            if row['ground']!=pred[uid]['joint']:
                raise ValueError('ground mismatch')
            out[uid] = row
    return out,seal


def score(scope,run,root,folder,out):
    index,q = (inputs(scope,k) for k in ('index.json','questions.json'))
    pred,_,_ = read_decisions(scope,run,q)
    rows,receipt = verify_images(root,folder,run,scope,q,pred)
    groups = defaultdict(list)
    for i in sorted(rows):
        m = index[i]
        for tag in ('full','clean'):
            if tag=='clean' and m['train_overlap']:
                continue
            key = m['dataset']+'/'+tag
            groups[key].append(i)
            groups[key+'/'+m['subset']].append(i)
    gold = inputs(scope,'gold.json')
    pairs = pair_ids(index,pred,gold)
    results = defaultdict(dict)
    for a,b in (('partition','continuous'),('continuous','ground'),('partition','ground')):
        alias = {i:dict(joint=r[a],control=r[b]) for i,r in rows.items()}
        for key,ids in groups.items():
            results[key][a+'_minus_'+b] = compare(ids,index,alias,gold,'control',pairs)
    print(write(out,dict(scope=SCOPE_SHA,receipt=receipt,results=results,
         scorer=sha(Path(__file__)),comparison=sha(Path('scripts/v4_s3d_attribution.py')),
         evidence_verified=False,post_hoc=True)))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
