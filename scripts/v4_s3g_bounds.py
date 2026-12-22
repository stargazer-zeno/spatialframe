"""Bound the impact of invalid specialist outputs without guessing answers.

Usage: S3A S3D S3G_DATASET NEW_JSON. Verify sealed semantic indices, then use
labels only offline. Upper bounds grant every unknown turn correctness but
never erase a valid wrong turn. No upper bound is a prediction or score.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3_score import paired
from v4_s3g_specialist import PLAN
from v4_s3d_direct import load_jobs


def cases(seq, target):
    """Unresolved examples can flip only if no observed answer is incorrect."""
    if not seq or target < 0:
        raise ValueError('missing turns or target')
    native = int(seq[0]==target)
    native_max = int(seq[0]<0 or native)
    circular = int(all(x==target for x in seq))
    circular_max = int(all(x<0 or x==target for x in seq))
    if native and not circular:
        if any(x>=0 and x!=target for x in seq[1:]):
            reason = 'valid_error'
        else:
            reason = 'invalid_only'
    else:
        reason = None
    return (native,native_max,circular,circular_max), reason


def bounds(ids, index, pred, gold, column, intervals):
    geom = np.asarray([int(pred[i][0]==gold[i]) for i in ids])
    outcomes = [cases(pred[i][column],gold[i]) for i in ids]
    errors = Counter(r for _,r in outcomes if r is not None)
    values = np.asarray([v for v,_ in outcomes])
    groups = [index[i]['group'] for i in ids]
    result = dict(n=len(ids),groups=len(set(groups)),geometry=int(geom.sum()),native_to_circular_loss=errors)
    for j, key in [(0,'native'),(2,'circular')]:
        observed,upper = values[:,j],values[:,j+1]
        row = dict(observed=int(observed.sum()),ceiling=int(upper.sum()),
                   unresolved=int((upper-observed).sum()),certainly_wrong=int((1-upper).sum()))
        if intervals:
            row['geometry_minus_ceiling'] = paired(groups,geom,upper,np.ones(len(ids),dtype=int))
        result[key] = row
    if sum(errors.values())!=result['native']['observed']-result['circular']['observed']:
        raise ValueError('loss count mismatch')
    return result


def positions(seq, target, orders):
    """Align outcomes by target letter, even when order of turns differs."""
    width = len(seq)
    if len(orders)!=width or width not in (2,4):
        raise ValueError('rotation size')
    displayed = {}
    for k,perm in zip(seq,orders,strict=True):
        if sorted(perm)!=list(range(width)) or perm.index(target) in displayed:
            raise ValueError('not balanced by target letter')
        displayed[perm.index(target)] = -1 if k<0 else perm.index(k)
    return [displayed[j] for j in range(width)]


def by_letter(ids, index, data, gold, column, orders):
    result = {}
    for width in (2,4):
        chosen = [i for i in ids if len(data[i][column])==width]
        if not chosen:
            continue
        groups = np.asarray([index[i]['group'] for i in chosen])
        a = np.asarray([positions(data[i][column],gold[i],orders[i]) for i in chosen])
        valid = (a>=0).all(axis=1)
        same = (a==a[:,0:1]).all(axis=1) & valid
        hits = (a==np.arange(width)).astype(int)
        output = dict(n=len(a),groups=len(set(groups)),all_valid=int(valid.sum()),
                      always_same_letter=[int((same & (a[:,0]==j)).sum()) for j in range(width)],
                      correct_by_target=hits.sum(0).tolist(),
                      invalid_by_target=(a<0).sum(0).tolist(),
                      valid_correct_by_target=hits[valid].sum(0).tolist())
        if width==2:
            # For two options a semantic switch implies a constant letter.
            flip = sum(min(data[i][column])>=0 and len(set(data[i][column]))>1 for i in chosen)
            if flip!=int(same.sum()):
                raise ValueError('binary position mismatch')
            for name,mask in [('all',np.ones(len(a),dtype=bool)),('both_valid',valid)]:
                if mask.any():
                    output[name+'_A_minus_B'] = paired(groups[mask],hits[mask,0],hits[mask,1],
                                                        np.ones(mask.sum(),dtype=int))
        result[str(width)] = output
    return result


def evaluate(scope, s3d, report, dest):
    audit = json.loads((report/'audit.json').read_bytes())
    if (audit['scope']!=SCOPE_SHA or audit['protocol']!=PLAN or
            audit['columns']!=['geometry','strict','displayed'] or audit['evidence_verified'] is not False):
        raise ValueError('wrong source')
    summary = json.loads(checked(report/'comparison.json',audit['comparison']))
    data = json.loads(gzip.decompress(checked(report/'predictions.json.gz',audit['predictions'])))
    ds = summary['dataset']
    if ds!=audit['receipt']['protocol']['dataset']:
        raise ValueError('different datasets')
    index, q = (inputs(scope,k) for k in ('index.json','questions.json'))
    if set(data)!={i for i,m in index.items() if m['dataset']==ds}:
        raise ValueError('incomplete subset')
    by = defaultdict(list)
    for i,(geom,a,b) in sorted(data.items()):
        n = len(q[i]['options'])
        if (len(a)!=n or len(b)!=n or any(type(x)!=int or x < -1 or x >= n for x in [geom,*a,*b])
                or any(x>=0 and x!=y for x,y in zip(a,b,strict=True))):
            raise ValueError('invalid semantic record')
        by['full'].append(i)
        by['subset/'+index[i]['subset']].append(i)
        if not index[i]['train_overlap']:
            by['clean'].append(i)
    orders = defaultdict(list)
    for job,_,_ in load_jobs(scope,s3d/'direct',ds,False):
        seq = orders[job['uid']]
        if len(seq)!=job['turn']:
            raise ValueError('unexpected rotation order')
        seq.append(job['perm'])
    if set(orders)!=set(data):
        raise ValueError('missing positions')
    gold = inputs(scope,'gold.json')
    result = {}
    for name,ids in by.items():
        major = name in ('full','clean')
        entry = {}
        for column,mode in enumerate(('strict','displayed'),1):
            row = entry[mode] = bounds(ids,index,data,gold,column,major)
            if major:
                row['positions'] = by_letter(ids,index,data,gold,column,orders)
                ref = summary['results'][name][mode]
                if (row['geometry']!=ref['geometry_correct'] or row['native']['observed']!=ref['direct']['correct']
                        or row['circular']['observed']!=ref['direct']['circular_correct']):
                    raise ValueError('source score mismatch')
        result[name] = entry
    print(write(dest,dict(dataset=ds,source=sha(report/'audit.json'),script=sha(Path(__file__)),
                 results=result,posthoc=True,evidence_verified=False)))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
