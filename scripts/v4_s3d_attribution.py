"""Decompose S3d scene deltas. Usage: S3A_RUN S3D_RUN NEW_JSON.

Read sealed decision pairs, build simple controls without answers and account
for gained/lost coverage separately from changes on common predictions.
Show frame tasks and mirrored question pairs in both data sources.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import inputs,SCOPE_SHA
from v4_s3_score import paired
from v4_s3d_detect import plan
from v4_s3d_scene_score import read_decisions,pair_ids


def controls(row,actors):
    # With two identical nouns, NMS at .65 makes the joint optimum the
    # first two distinct detections. Else use the independent top boxes.
    joint,first = row['joint'],row['independent']
    repeated = len(set(actors))!=len(actors)
    if repeated and len(actors)!=2:
        raise ValueError('unexpected arity')
    return dict(row,repeat_only=joint if repeated else first,
                rescue=first if joint<0 else joint)


def attribute(a,b,y):
    if a<0 and b<0:
        return 'neither_available'
    if a<0:
        return 'lost_correct' if b==y else 'lost_incorrect'
    if b<0:
        return 'added_correct' if a==y else 'added_incorrect'
    if a==b:
        return 'same_correct' if a==y else 'same_incorrect'
    return 'fix' if a==y else 'break' if b==y else 'different_wrong'


def compare(ids,index,pred,gold,method,pairs):
    audit = Counter(attribute(pred[i]['joint'],pred[i][method],gold[i]) for i in ids)
    a,b = [np.asarray([pred[i][k] for i in ids]) for k in ('joint',method)]
    groups = [index[i]['group'] for i in ids]
    y = np.asarray([gold[i] for i in ids])
    shift = paired(groups,a,b,y)
    if (shift['wins']!=audit['fix']+audit['added_correct'] or
            shift['losses']!=audit['break']+audit['lost_correct']):
        raise ValueError('win/loss breakdown')
    ok = (a>=0)&(b>=0)
    r = dict(n=len(ids),joint=int((a==y).sum()),control=int((b==y).sum()),events=audit,
             delta=shift,common_n=int(ok.sum()),common_joint=int((ok&(a==y)).sum()),
             common_control=int((ok&(b==y)).sum()))
    keys = set(ids)
    matched = [(i,j) for i,j in pairs if i in keys and j in keys]
    if matched:
        def hits(m):
            return np.array([int(pred[i][m]==gold[i] and pred[j][m]==gold[j]) for i,j in matched])
        x,z = hits('joint'),hits(method)
        r['pairs'] = dict(n=len(x),joint=int(x.sum()),control=int(z.sum()),
            delta=paired([index[i]['group'] for i,_ in matched],x,z,np.ones(len(x),dtype=int)))
    return r


def score(scope,run,out):
    index,q = (inputs(scope,k) for k in ('index.json','questions.json'))
    pred,_,receipts = read_decisions(scope,run,q)
    _,mapping = plan(scope)
    by = defaultdict(list)
    for uid in sorted(pred):
        meta = index[uid]
        query = mapping[uid]['query']
        pred[uid] = controls(pred[uid],query['actors'])
        for tag in ('full','clean'):
            if tag=='clean' and meta['train_overlap']:
                continue
            key = meta['dataset']+'/'+tag
            by[key].append(uid)
            if query['task'] in ('lateral','front','facing'):
                by[key+'/frame'].append(uid)
                by[key+'/'+query['task']].append(uid)
            if len(set(query['actors']))<len(query['actors']):
                by[key+'/repeated'].append(uid)
    gold = inputs(scope,'gold.json')
    pairs = pair_ids(index,pred,gold)
    result = {}
    for key,ids in by.items():
        modes = ('independent','repeat_only','rescue') if key.count('/')==1 else (
            ('independent',) if key.endswith('/repeated') else ('camera','horizontal','planar'))
        result[key] = {m:compare(ids,index,pred,gold,m,pairs) for m in modes}
    print(write(out,dict(scope=SCOPE_SHA,replay=receipts['replay']['sha256'],
        code=sha(Path(__file__)),results=result,evidence_verified=False)))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
