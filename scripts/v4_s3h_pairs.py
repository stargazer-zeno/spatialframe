"""Decompose paired success into single hits and double misses after S3h.

Usage: S3A_RUN S3H_MATCHED_DIR NEW_JSON. Offline post-hoc analysis checks
published joint counts, pair membership, and the two-hit accounting identity.
Separate absent answers from two valid but incorrect predictions.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3d_scene_score import pair_ids
from v4_s3h_overlap import clustered


def profile(pairs, answers, method, gold):
    counts = Counter()
    hits, valid, wrong = [], [], []
    for i,j in pairs:
        a,b = answers[i][method],answers[j][method]
        ok = (a==gold[i])+(b==gold[j])
        both_valid = min(a,b)>=0
        hits.append(ok)
        valid.append(both_valid)
        wrong.append(both_valid and ok==0)
        counts['both' if ok==2 else 'one' if ok==1 else 'neither']+=1
        counts['original_correct']+=int(a==gold[i])
        counts['flipped_correct']+=int(b==gold[j])
        counts['both_valid']+=int(both_valid)
        counts['both_valid_wrong']+=int(both_valid and ok==0)
        counts['obeys_transform']+=int(both_valid and (a==b)==(gold[i]==gold[j]))
    if sum(hits)!=len(pairs)+counts['both']-counts['neither']:
        raise ValueError('pair accounting')
    return counts,np.array(hits),np.array(valid),np.array(wrong)


def compare(pairs,answers,gold,index,control):
    groups=np.array([index[i]['group'] for i,j in pairs])
    left,x,lv,lw=profile(pairs,answers,'none',gold)
    right,y,rv,rw=profile(pairs,answers,control,gold)
    complete=lv & rv
    matrix=np.zeros((3,3),dtype=int)
    np.add.at(matrix,(x,y),1)
    def diff(a,b):
        return clustered(groups,a.astype(int)-b.astype(int))
    delta_hits=int((x-y).sum())
    delta_neither=int((x==0).sum()-(y==0).sum())
    if delta_hits+delta_neither!=int((x==2).sum()-(y==2).sum()):
        raise ValueError('decomposition')
    return dict(n=len(pairs),groups=len(set(groups)),posterior=left,control=right,
                control_method=control,posterior_rows_control_columns=matrix.tolist(),
                delta_hits=delta_hits,delta_neither=delta_neither,
                both=diff(x==2,y==2),neither=diff(x==0,y==0),both_wrong_valid=diff(lw,rw),
                all_four_valid=dict(n=int(complete.sum()),posterior_both=int((x[complete]==2).sum()),
                    control_both=int((y[complete]==2).sum()),posterior_neither=int((x[complete]==0).sum()),
                    control_neither=int((y[complete]==0).sum()),
                    both=clustered(groups[complete],(x[complete]==2).astype(int)-(y[complete]==2).astype(int))
                       if complete.any() else None))


def evaluate(scope,folder,out):
    receipt=json.loads((folder/'audit.json').read_bytes())
    if receipt['scope']!=SCOPE_SHA or receipt['script']!=sha(Path('scripts/v4_s3h_overlap.py')):
        raise ValueError('wrong comparison')
    baseline=json.loads(checked(folder/'results.json',receipt['results']))
    records=json.loads(gzip.decompress(checked(folder/'predictions.json.gz',receipt['predictions'])))
    answers={i:r['answers'] for i,r in records.items()}
    index,questions,gold=(inputs(scope,k) for k in ('index.json','questions.json','gold.json'))
    ids={i for i,r in index.items() if r['dataset'] in ('3DSRBench','HSSD')}
    pairs=pair_ids(index,ids,gold)
    results={}
    for ds,control in [('3DSRBench','sympl'),('HSSD','direct')]:
        selected=[(i,j) for i,j in pairs if i in answers and j in answers and index[i]['dataset']==ds]
        if any(questions[i]['options']!=questions[j]['options'] for i,j in selected):
            raise ValueError('incomparable semantic indices')
        for kind in ('all','change','preserve'):
            part=[(i,j) for i,j in selected if kind=='all' or (gold[i]!=gold[j])==(kind=='change')]
            old=baseline[ds+'/all']['mirror'][kind]
            methods=[control,'first','s3d']
            if ds=='3DSRBench':
                methods.extend(['analytic','pixel'])
            for other in methods:
                row=compare(part,answers,gold,index,other)
                if (len(part)!=old['n'] or row['both']!=old['scores'][other]['posterior_minus'] or
                        [row['posterior']['both']]!=old['scores']['none']['correct'] or
                        [row['control']['both']]!=old['scores'][other]['correct']):
                    raise ValueError('pair count drift')
                results[ds+'/'+kind+'/'+other]=row
    print(write(out,dict(script=sha(Path(__file__)),audit=sha(folder/'audit.json'),
                results=results,posthoc=True,evidence_verified=False)))


if __name__=='__main__':
    evaluate(*map(Path,sys.argv[1:]))
