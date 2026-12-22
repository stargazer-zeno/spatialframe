"""Post hoc depth degeneracy analysis. Usage: S3A_RUN S3D_RUN NEW_JSON.

On a zero median inverse depth only, compare the already measured planar
proxy to the median over strictly positive pixels. Leave original decisions
unchanged elsewhere. Recheck stored maps, preserve all failures and compare
both alternatives on exactly the same decision opportunities.
"""
from collections import defaultdict
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from mirrorframe.scene_queries_v4 import Scene
from mirrorframe.scene_geometry_v4 import replay
from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import inputs,SCOPE_SHA
from v4_s3c_score import table
from v4_s3d_detect import plan
from v4_s3d_scene_score import normalize,read_decisions
from v4_s3d_verify import records


def positive_scale(field):
    a = field.astype(np.float32)
    if not np.isfinite(a).all() or a.min()<0 or np.median(a)!=0 or a.max()<=0:
        raise ValueError('not a zero-median map with finite positive support')
    return float(np.median(a[a>0]))


def score(scope,run,out):
    index,questions = (inputs(scope,k) for k in ('index.json','questions.json'))
    pred,answers,receipts = read_decisions(scope,run,questions)
    tasks,mapping = plan(scope)
    scenes = records(run/'replay/scenes.jsonl',tasks,'key')
    changes,groups,scales = {},defaultdict(list),{}
    with ZipFile(run/'depth/maps.zip') as z:
        for uid,row in sorted(mapping.items()):
            meta = index[uid]
            ds = meta['dataset']
            entry = pred[uid]
            scene = scenes[row['observation']]
            groups[ds].append(uid)
            if not meta['train_overlap']:
                groups[ds+'/clean'].append(uid)
            entry['use_planar'] = entry['positive'] = entry['joint']
            if answers[uid]['answers']['joint']['reason']!='depth':
                continue
            if scene['scale']!=0:
                raise ValueError('unrelated failure')
            key = meta['assets'][0]['image_sha256']
            if key not in scales:
                arr = np.load(io.BytesIO(z.read(key+'.npy')),allow_pickle=False)
                scales[key] = positive_scale(arr)
            query = Scene(**row['query'])
            decision = replay(query,dict(scene,scale=scales[key]))['joint']
            if list(decision['ranks'])!=answers[uid]['answers']['joint']['ranks']:
                raise ValueError('changed entity selection')
            labels = list(map(normalize,questions[uid]['options']))
            entry['positive'] = -1 if decision['answer'] is None else labels.index(decision['answer'])
            entry['use_planar'] = entry['planar']
            changes[uid] = dict(positive=entry['positive'],use_planar=entry['planar'])
            groups[ds+'/affected'].append(uid)
            groups[ds+'/affected/'+query.task].append(uid)
    gold = inputs(scope,'gold.json')
    metrics = {k:table(v,index,pred,gold,('positive','use_planar','joint')) for k,v in groups.items()}
    print(write(out,dict(scope=SCOPE_SHA,post_hoc=True,code=sha(Path(__file__)),
        replay=receipts['replay']['sha256'],maps=len(scales),changed=len(changes),
        results=metrics,evidence_verified=False)))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
