"""Recheck sealed AV2 driver swaps and derive dev-only geometric prelabels.

Usage: AV2_RUN S2_RUN MEASURED NEW_RUN NEW_REPORT. Reconstruct every
decision before binding three-dimensional vehicle tracks. Generate one
fixed human-review draw per group of 20 and save only anonymous results
and aggregates to the report. Review files and images stay on NAS.
"""
from collections import Counter, defaultdict
from itertools import combinations
import gzip
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

from mirrorframe.av2_input_v4 import parse, assign
from v4_av2_project import QUAT, XYZ, rot, vec
from v4_av2_verify import locate
from v4_s1_dev import paired_power
from v4_s3_assets import sha
from v4_s3_population import checked, write
from v4_s3_score import paired, SEED
from v4_s3i_observe import PLAN, PUBLIC, PROBES, sources, queries, decide

AVMAN='036c35197880e88eec72debeb286c170475ee6304345c8a1dfbee83f561a5907'
AVAUD='15259e1dd0408230b9b5319e00a5d7fa1565d83cbcf917411ff339628984d8e8'
ORDER=20261229
METHODS=('screen','heading','base','viewer','target','both')


def verify(av,s2,folder):
    seal=json.loads((folder/'seal.json').read_bytes())
    if (seal['source']!=PUBLIC or seal['plan']!=PLAN or seal['probes']!=PROBES or
            seal['evidence_verified'] is not False):
        raise ValueError('unexpected seal')
    for name,h in seal['code'].items():
        checked(Path(name),h)
    viewers,obs,meta=sources(av,s2)
    pred=json.loads(checked(folder/'predictions.json',seal['predictions']))
    public={}
    calls=Counter()
    if set(seal['files'])!=set(meta['files']):
        raise ValueError('coverage')
    for key,v in viewers.items():
        file=key+'.json'
        bank=json.loads(checked(folder/'observations'/file,seal['files'][file]))
        prev=json.loads(checked(s2/'probes'/file,meta['files'][file]))['local']
        if bank[v]['full']!=obs[key]['oa'] or bank[v]['local']!=prev[v]:
            raise ValueError('legacy observation drift')
        for color,record in bank.items():
            local=record['local']
            if assign(obs[key]['rings'][color],local['dets'])!=local['best']:
                raise ValueError('detection changed')
            if color in prev and any(local[k]!=prev[color][k] for k in ('dets','best','region')):
                raise ValueError('cached detection drift')
            calls.update({k:record[k] for k in ('new_full','new_local','new_detect')})
        for row in queries(key):
            i=row['id']
            if i in public or pred[i]!=decide(row['question'],row['options'],obs[key],bank):
                raise ValueError('decision replay')
            public[i]=row
    if public.keys()!=pred.keys() or len(pred)!=360:
        raise ValueError('incomplete prediction file')
    return public,pred,calls,seal


def prelabel(vehicles,v,t):
    if v==t or len({r['track_uuid'] for r in vehicles})!=3:
        raise ValueError('vehicle identity')
    viewer,target=vehicles[v],vehicles[t]
    displacement=vec(target,XYZ)-vec(viewer,XYZ)
    axis=rot(vec(viewer,QUAT))[:,1]
    lateral=float(displacement@axis)
    distance=float(np.linalg.norm(displacement))
    if not (math.isfinite(distance) and math.isfinite(lateral) and distance>0):
        raise ValueError('invalid relative position')
    valid=abs(lateral)>=max(2.,.24*distance)
    return (int(lateral<0) if valid else None),lateral,distance


def bind(av,public,pred):
    manifest=json.loads(checked(Path('reports/v4_av2_pilot/manifest.json'),AVMAN))
    audit=json.loads(checked(Path('reports/v4_av2_pilot/audit.json'),AVAUD))
    def dev(name):
        file='dev.'+name+'.json'
        return json.loads(checked(av/'cohort'/file,manifest['files'][file]))
    src=dev('sources')
    sites=json.loads(checked(av/'site_clusters.json',audit['source']['sites_sha256']))['memberships']['dev']
    old={r['id']:r for r in dev('private')}
    keys={source['key'] for source in src.values()}
    frames={r['key']:r for r in json.loads(checked(av/'frames.json',manifest['inputs']['frames.json']))
            if r['key'] in keys}
    if len(keys)!=60 or set(frames)!=keys or set(src)!=set(sites) or len(set(sites.values()))!=54:
        raise ValueError('wrong dev cohort')
    rows={}
    for i,row in public.items():
        key=row['image_sha256']
        s=src[key]
        frame=frames[s['key']]
        if frame['sha']!=s['raw_sha256'] or frame['city'] not in ('WDC','PAO'):
            raise ValueError('unrecognized source')
        a=frame['aligned']
        q=parse(row['question'])
        v,t=[s['names'].index(x) for x in (q.viewer,q.target)]
        y,lateral,distance=prelabel(a['vehicles'],v,t)
        if v==0 and not math.isclose(lateral,a['lateral'][t-1],abs_tol=1e-8):
            raise ValueError('legacy geometry')
        if i in old and (old[i]['answer']!=int(lateral<0) or old[i]['group']!=key or
                         old[i]['viewer_track']!=a['vehicles'][v]['track_uuid'] or
                         old[i]['target_track']!=a['vehicles'][t]['track_uuid']):
            raise ValueError('legacy label')
        matches={}
        for m,d in pred[i]['decisions'].items():
            matches[m]=all(d['match'][name] is not None and locate(d['match'][name],a['boxes'],j)
                           for name,j in [(q.viewer,v),(q.target,t)])
        rows[i]=dict(id=i,group=key,site=sites[key],viewer=q.viewer,target=q.target,
            viewer_track=a['vehicles'][v]['track_uuid'],target_track=a['vehicles'][t]['track_uuid'],
            answer=y,lateral_m=lateral,distance_m=distance,previous=i in old,original_viewer=v==0,
            human_review=None,evidence_verified=False,matches=matches)
    return rows


def review_groups(ids):
    seq=sorted(ids)
    if len(set(seq))!=len(seq):
        raise ValueError('duplicate review ids')
    rng=random.Random(ORDER)
    rng.shuffle(seq)
    groups=[]
    for i in range(0,len(seq),20):
        part=seq[i:i+20]
        groups.append(dict(group=part,sample=rng.choice(part)))
    return seq,groups


def pairs(rows,axis):
    if axis not in ('viewer','target'):
        raise ValueError('unknown role')
    fixed='target' if axis=='viewer' else 'viewer'
    groups=defaultdict(list)
    for i,row in rows.items():
        groups[row['group'],row[fixed]].append(i)
    out=[]
    for ids in groups.values():
        if len(ids)>2:
            raise ValueError('extra candidate')
        for i,j in combinations(sorted(ids),2):
            if rows[i][axis]==rows[j][axis] or rows[i]['site']!=rows[j]['site']:
                raise ValueError('invalid role pair')
            out.append((i,j))
    return sorted(out)


def contrast(a,b,sites):
    return paired(sites,np.asarray(a,int),np.asarray(b,int),np.ones(len(a),int))


def planning(a,b,sites):
    diff=np.asarray(a,int)-np.asarray(b,int)
    q=float(np.abs(diff).mean())
    _,ix=np.unique(sites,return_inverse=True)
    size=np.bincount(ix)
    discord=np.bincount(ix,weights=np.abs(diff))
    rng=np.random.default_rng(SEED)
    draws=rng.integers(len(size),size=(10000,len(size)))
    rates=discord[draws].sum(1)/size[draws].sum(1)
    lo,hi=np.quantile(rates,[.025,.975])
    return dict(discordance=q,group_ci=[float(lo),float(hi)],
                iid_pairs_for_5pp=paired_power(q) if q>=.05 else None,
                iid_at_upper_discordance=paired_power(float(hi)) if hi>=.05 else None)


def joint(items,rows,answers):
    if not items:
        return dict(n=0)
    sites=[rows[i]['site'] for i,j in items]
    scores={}
    hits={}
    for m in METHODS:
        counts=Counter()
        hits[m]=[]
        for i,j in items:
            a,b=answers[i][m],answers[j][m]
            x,y=rows[i]['answer'],rows[j]['answer']
            n=int(a==x)+int(b==y)
            hits[m].append(n==2)
            counts[('neither','one','both')[n]]+=1
            if a is not None and b is not None:
                counts['both_valid']+=1
                counts['correct_change_pattern']+=int((a!=b)==(x!=y))
                counts['two_valid_errors']+=int(n==0)
        scores[m]=counts
    return dict(n=len(items),images=len({rows[i]['group'] for i,_ in items}),sites=len(set(sites)),
                scores=scores,viewer_minus_base=contrast(hits['viewer'],hits['base'],sites),
                planning=planning(hits['viewer'],hits['base'],sites))


def summarize(rows,pred):
    eligible={i:r for i,r in rows.items() if r['answer'] is not None}
    answers={i:dict(screen=r['screen'],heading=r['heading'],**{k:v['y'] for k,v in r['decisions'].items()})
             for i,r in pred.items()}
    single={}
    for name,ids in [('all',list(eligible)),('original_viewer',[i for i,r in eligible.items() if r['original_viewer']]),
                     ('other_viewer',[i for i,r in eligible.items() if not r['original_viewer']]),
                     ('previous',[i for i,r in eligible.items() if r['previous']]),
                     ('new',[i for i,r in eligible.items() if not r['previous']])]:
        hits={m:[answers[i][m]==rows[i]['answer'] for i in ids] for m in METHODS}
        scores={m:dict(correct=sum(hits[m]),answered=sum(answers[i][m] is not None for i in ids))
                for m in METHODS}
        for m in ('base','viewer','target','both'):
            scores[m].update(matched=sum(rows[i]['matches'][m] for i in ids),
                **{k:sum(pred[i]['decisions'][m][k] for i in ids) for k in ('det','oa')})
        single[name]=dict(n=len(ids),scores=scores,
            viewer_minus_base=contrast(hits['viewer'],hits['base'],[rows[i]['site'] for i in ids]) if ids else None)
    swaps={}
    for axis in ('viewer','target'):
        all_pairs=pairs(rows,axis)
        if len(all_pairs)!=180:
            raise ValueError('wrong total pair count')
        items=pairs(eligible,axis)
        swaps[axis]=dict(excluded=180-len(items),all=joint(items,rows,answers))
        for name,flag in [('change',True),('preserve',False)]:
            swaps[axis][name]=joint([(i,j) for i,j in items if
                    (rows[i]['answer']!=rows[j]['answer'])==flag],rows,answers)
    compact={i:dict(predictions=answers[i],eligible=i in eligible,previous=r['previous'],
                    original_viewer=r['original_viewer'],matches=r['matches']) for i,r in rows.items()}
    return dict(single=single,swaps=swaps,excluded=len(rows)-len(eligible)),compact


def score(av,s2,folder,run,report):
    public,pred,calls,source=verify(av,s2,folder)
    rows=bind(av,public,pred)
    summary,compact=summarize(rows,pred)
    seq,groups=review_groups(i for i,r in rows.items() if r['answer'] is not None)
    cohort=run/'cohort'
    cohort.mkdir(parents=True)
    files={name:write(cohort/name,values) for name,values in [('dev.public.json',[public[i] for i in seq]),
           ('dev.private.json',[rows[i] for i in seq]),('dev.review.json',groups)]}
    full=write(run/'all.private.json',rows)
    manifest=write(cohort/'manifest.json',dict(files=files,order_seed=ORDER,source=AVMAN,
                   all_private=full,actual_human_reviews=0,evidence_verified=False))
    report.mkdir(parents=True)
    predictions=report/'predictions.json.gz'
    predictions.write_bytes(gzip.compress(json.dumps(compact,sort_keys=True,separators=(',',':')).encode(),mtime=0))
    h=write(report/'results.json',summary)
    print(write(report/'audit.json',dict(source=sha(folder/'seal.json'),files=source['code'],
            measurements=calls,seconds=source['seconds'],protocol=PLAN,review_manifest=manifest,
            groups=len(groups),draws=10000,seed=SEED,scorer=sha(Path(__file__)),results=h,
            predictions=sha(predictions),actual_human_reviews=0,evidence_verified=False)))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
