"""Cross-check S3i dev prelabels, joint outcomes and coverage without rerunning models.

Usage: AV2_RUN MEASURED SCORED_RUN REPORT NEW_JSON. Use independent inverse
quaternion rotation and track-based pairing, compare original S1 predictions
on repeated prompts and count changed answers by observable failure mode.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np


from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3i_observe import PLAN,PUBLIC
from v4_s3i_score import AVMAN, METHODS, review_groups


def inverse_rotate(wxyz,vector):
    """Apply q-conjugate times displacement times q, without a rotation matrix."""
    def mul(a,b):
        u,x=a[0],a[1:]
        v,y=b[0],b[1:]
        return np.r_[u*v-np.dot(x,y),u*y+v*x+np.cross(x,y)]
    q=np.asarray(wxyz,dtype=float)
    if not np.isclose(np.linalg.norm(q),1.,atol=.001):
        raise ValueError('quaternion norm')
    q=q/np.linalg.norm(q)
    return mul(mul(q*[1,-1,-1,-1],np.r_[0.,vector]),q)[1:]


def crosscheck(av,folder,run,report,out):
    audit=json.loads((report/'audit.json').read_bytes())
    if (audit['protocol']!=PLAN or audit['scorer']!=sha(Path('scripts/v4_s3i_score.py'))
            or audit['actual_human_reviews']!=0 or audit['evidence_verified'] is not False):
        raise ValueError('not a development audit')
    seal=json.loads(checked(folder/'seal.json',audit['source']))
    decisions=json.loads(checked(folder/'predictions.json',seal['predictions']))
    meta=json.loads(checked(run/'cohort/manifest.json',audit['review_manifest']))
    labels=json.loads(checked(run/'all.private.json',meta['all_private']))
    packed=json.loads(gzip.decompress(checked(report/'predictions.json.gz',audit['predictions'])))
    summary=json.loads(checked(report/'results.json',audit['results']))
    manifest=json.loads(checked(Path('reports/v4_av2_pilot/manifest.json'),AVMAN))
    sensor=json.loads(checked(Path('reports/v4_av2_pilot/predictions.json'),PUBLIC))
    previous=json.loads(checked(av/'dev/predictions.json',sensor['files']['predictions.json']))
    src=json.loads(checked(av/'cohort/dev.sources.json',manifest['files']['dev.sources.json']))
    keys={v['key'] for v in src.values()}
    tracks={r['key']:{v['track_uuid']:v for v in r['aligned']['vehicles']}
            for r in json.loads(checked(av/'frames.json',manifest['inputs']['frames.json'])) if r['key'] in keys}
    if not (labels.keys()==decisions.keys()==packed.keys() and len(labels)==360):
        raise ValueError('size mismatch')
    valid={}
    events=Counter()
    changed=[]
    margin=[]
    for i,r in labels.items():
        cars=tracks[src[r['group']]['key']]
        v,t=cars[r['viewer_track']],cars[r['target_track']]
        q=[v[k] for k in ('qw','qx','qy','qz')]
        shift=np.array([t[k]-v[k] for k in ('tx_m','ty_m','tz_m')])
        y=float(inverse_rotate(q,shift)[1])
        cutoff=max(2.,.24*float(np.linalg.norm(shift)))
        margin.append(abs(abs(y)-cutoff))
        expected=int(y<0) if abs(y)>=cutoff else None
        if (abs(r['lateral_m']-y)>1e-8 or r['answer']!=expected or
                packed[i]['eligible']!=(expected is not None) or r['previous']!=(i in previous)):
            raise ValueError('inverse rotation or exposure mismatch')
        if i in previous and previous[i]['pred']['ray_height']!=packed[i]['predictions']['base']:
            raise ValueError('repeated prompt mismatch')
        if expected is None:
            continue
        valid[i]=expected
        rec=decisions[i]['decisions']
        if rec['base']['y']!=rec['viewer']['y']:
            changed.append(dict(previous=r['previous'],corrected=rec['viewer']['y']==expected,
                mode_before=rec['base']['mode'],mode_after=rec['viewer']['mode'],
                matched_before=r['matches']['base'],matched_after=r['matches']['viewer']))
        events['previous']+=int(i in previous)
        events['left' if expected==0 else 'right']+=1
    seq,groups=review_groups(valid.keys())
    if groups!=json.loads(checked(run/'cohort/dev.review.json',meta['files']['dev.review.json'])):
        raise ValueError('review mismatch')
    for k in ('public','private'):
        filename='dev.'+k+'.json'
        if seq!=[r['id'] for r in json.loads(checked(run/'cohort'/filename,meta['files'][filename]))]:
            raise ValueError('wrong draw order')
    for axis,fixed in [('viewer','target_track'),('target','viewer_track')]:
        by=defaultdict(list)
        for i in valid:
            row=labels[i]
            by[row['group'],row[fixed]].append(i)
        complete=[p for p in by.values() if len(p)==2]
        if any(len(p)>2 for p in by.values()):
            raise ValueError('duplicate track')
        for name in ('all','change','preserve'):
            selected=[(i,j) for i,j in complete if name=='all' or (valid[i]!=valid[j])==(name=='change')]
            table=summary['swaps'][axis][name]
            if len(selected)!=table['n']:
                raise ValueError('track membership')
            for m in METHODS:
                ok={i:int(packed[i]['predictions'][m]==valid[i]) for i in valid}
                counts=Counter(ok[i]+ok[j] for i,j in selected)
                for n,key in enumerate(('neither','one','both')):
                    if table['scores'][m].get(key,0)!=counts[n]:
                        raise ValueError('joint score drift')
    print(write(out,dict(check=sha(Path(__file__)),source=sha(report/'audit.json'),
         inverse_rotation_count=len(labels),minimum_cutoff_gap_m=min(margin),valid=events,
         changed=changed,track_pair_tables=6,evidence_verified=False)))


if __name__=='__main__':
    crosscheck(*map(Path,sys.argv[1:]))
