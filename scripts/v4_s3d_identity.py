"""Post hoc MirrorQA screen reversal and limb decomposition.

Usage: S3A_RUN S3D_RUN NEW_JSON. Recount sealed native predictions, holding
the selected landmark fixed. Include ties as errors. Partition four-choice
answers by side and limb without giving the gold limb to any selector.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys

from mirrorframe.body_geometry_v4 import option,swap
from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import inputs,SCOPE_SHA
from v4_s3c_score import table
from v4_s3d_body_score import check
from v4_s3d_verify import verify,records


def reverse(labels,idx):
    return -1 if idx<0 else labels.index(swap(labels[idx]))


def components(labels,answer,gold):
    if answer<0:
        return 'invalid'
    a,b = labels[answer].split()
    c,d = labels[gold].split()
    return {(True,True):'both',(True,False):'side_only',(False,True):'limb_only',
            (False,False):'neither'}[(a==c,b==d)]


def score(scope,run,out):
    index,q = (inputs(scope,k) for k in ('index.json','questions.json'))
    ids = sorted(i for i,m in index.items() if m['dataset']=='MirrorQA')
    pose = verify(run/'pose',['pose.jsonl'])
    patch = verify(run/'patch',['patch.jsonl','batches.json'])
    if patch['protocol']['pose']!=pose['sha256']:
        raise ValueError('pose drift')
    traces = records(run/'pose/pose.jsonl',ids)
    answers = records(run/'patch/patch.jsonl',ids)
    pred,labels,by = {},{},defaultdict(list)
    methods = ('hybrid','screen','inverse_screen')
    for uid in ids:
        req,views,_ = check(q[uid],traces[uid],answers[uid])
        names = labels[uid] = list(map(option,q[uid]['options']))
        row = views['native']
        row['inverse_screen'] = reverse(names,row['screen'])
        pred[uid] = {m:row[m] for m in methods}
        if len({names[v].partition(' ')[2] for v in pred[uid].values() if v>=0})>1:
            raise ValueError('inconsistent limb')
        if len({v<0 for v in pred[uid].values()})>1:
            raise ValueError('inconsistent availability')
        for key in ('all',str(len(names))+'way',req.species):
            by[key].append(uid)
        if req.four:
            by['specified' if req.restrict else 'unspecified'].append(uid)
    gold = inputs(scope,'gold.json')
    result = {}
    for k,group in by.items():
        r = table(group,index,pred,gold,methods)
        if all(len(labels[i])==4 for i in group):
            r['components'] = {m:Counter(components(labels[i],pred[i][m],gold[i]) for i in group) for m in methods}
        result[k] = r
    print(write(out,dict(scope=SCOPE_SHA,pose=pose['sha256'],patch=patch['sha256'],
               code=sha(Path(__file__)),post_hoc=True,evidence_verified=False,results=result)))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
