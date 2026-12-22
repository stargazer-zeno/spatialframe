"""Audit and aggregate S3d MirrorQA predictions. Usage: S3A_RUN S3D_RUN NEW_OUT.

Replay geometry and local patch ranking from independently sealed traces
before loading labels. Group by image source. Score generated reflections
only as a secondary consistency diagnostic with an assumed label transform.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from mirrorframe.body_geometry_v4 import option, swap, decide, patch_box
from v4_s3_assets import sha
from v4_s3_population import write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3_score import SEED, paired
from v4_s3c_score import table
from v4_s3d_patch import METHODS, VIEWS, validated
from v4_s3d_verify import records, verify


def to_index(labels, name):
    return -1 if name is None else labels.index(name)


def check(q, pose, result):
    req = validated(q,'native',pose['native'])
    labels = [option(x) for x in q['options']]
    if len(labels) != len(set(labels)):
        raise ValueError('duplicates')
    parsed = {}
    for view in VIEWS:
        obs = pose[view]
        r = validated(q,view,obs)
        items = result[view]['items']
        for c,item in zip(obs['candidates'],items,strict=True):
            expected = dict(c,patch=list(patch_box(r,c,obs['size'])),similarity=item['similarity'])
            if expected != item or not np.isfinite(item['similarity']):
                raise ValueError('candidate mismatch')
        pred = {m:decide(r,items,obs['size'],m) for m in METHODS}
        if pred != result[view]['predictions']:
            raise ValueError('ranking mismatch')
        parsed[view] = {m:to_index(labels,swap(a) if view=='reflection' and a else a) for m,a in pred.items()}
    available = {c['joint'] if req.four else c['joint'].split()[0] for c in pose['native']['candidates']}
    return req,parsed,{labels.index(name) for name in available}


def mirror(ids,index,pred,ref,gold):
    y = np.asarray([gold[i] for i in ids])
    result,success = {},{}
    groups = [index[i]['group'] for i in ids]
    for m in METHODS:
        a,b = (np.asarray([source[i][m] for i in ids]) for source in (pred,ref))
        valid = (a>=0) & (b>=0)
        ok = (a == y) & (b == y)
        success[m] = ok.astype(int)
        result[m] = dict(n=len(ids),both_available=int(valid.sum()),
            consistent=int((valid & (a==b)).sum()),both_correct=int(ok.sum()),
            only_original=int(((a==y)&(b!=y)).sum()),only_reflection=int(((a!=y)&(b==y)).sum()))
    for m in METHODS[1:]:
        result[m]['joint_delta'] = paired(groups,success['hybrid'],success[m],np.ones(len(ids),dtype=int))
    return result


def score(scope,run,out):
    index,questions = (inputs(scope,k) for k in ('index.json','questions.json'))
    ids = sorted(i for i,x in index.items() if x['dataset']=='MirrorQA')
    pose = verify(run/'pose',['pose.jsonl'])
    patch = verify(run/'patch',['patch.jsonl','batches.json'])
    if patch['protocol']['pose'] != pose['sha256'] or len(ids)!=1107:
        raise ValueError('inputs')
    traces = records(run/'pose/pose.jsonl',ids)
    responses = records(run/'patch/patch.jsonl',ids)
    pred,ref,support = {},{},{}
    by = defaultdict(list)
    for i in ids:
        req,values,support[i] = check(questions[i],traces[i],responses[i])
        pred[i],ref[i] = values['native'],values['reflection']
        for k in ('all',str(len(questions[i]['options']))+'way','part/'+req.part,'rule/'+req.rule,
                  'parser/'+req.species,'side_prompt' if req.subject else 'no_side_prompt'):
            by[k].append(i)
        if req.four:
            by['4way/'+('limb_specified' if req.restrict else 'limb_unspecified')].append(i)
    gold = inputs(scope,'gold.json')
    report = {}
    for k,group in by.items():
        row = table(group,index,pred,gold,METHODS)
        row.update(n=len(group),candidate_support=sum(gold[i] in support[i] for i in group),
                   candidate_counts=Counter(len(support[i]) for i in group))
        if k in ('all','2way','4way','side_prompt','no_side_prompt'):
            row['mirror_diagnostic'] = mirror(group,index,pred,ref,gold)
        report[k] = row
    out.mkdir(parents=True)
    summary = write(out/'body.json',report)
    print(write(out/'audit.json',dict(scope=SCOPE_SHA,pose=pose,patch=patch,
                 summary=summary,scorer=sha(Path(__file__)),bootstrap=dict(seed=SEED,draws=10000),
                 reflected_labels='assumed_left_right_swap',evidence_verified=False)))


if __name__ == '__main__':
    score(*map(Path,sys.argv[1:]))
