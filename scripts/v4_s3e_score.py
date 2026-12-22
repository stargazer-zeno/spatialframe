"""Audit pixel-only and CLIP controls. Usage: S3A_RUN S3D_RUN PRED_DIR NEW_OUT.

Recreate every image and text input. Compare relational labels to sealed
partitions independently of native accuracy. Verify semantic order against
the question, including the canonical order used for S3d facing targets.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from mirrorframe.canvas_pixels_v4 import VARIANTS
from mirrorframe.scene_queries_v4 import Scene
from v4_s3_assets import sha
from v4_s3_population import checked,write
from v4_s3_replay import inputs,parse
from v4_s3_score import paired,SEED
from v4_s3c_score import table
from v4_s3d_canvas import labels
from v4_s3d_detect import plan
from v4_s3d_patch_assets import verify as weights
from v4_s3d_verify import verify
from v4_s3e_readout import (PINS,PLAN,BATCH,COUNTS,PHOTOS,photo_jobs,canvas_jobs,audit)


def choice(scores):
    if len(scores)!=2 or not np.isfinite(scores).all():
        raise ValueError('bad score pair')
    return int(scores[1]>scores[0]) if scores[0]!=scores[1] else -1


def checked_score(row,item,pair):
    values=row.pop('scores')
    if row!=dict(item,text=sha256(json.dumps(pair).encode()).hexdigest()):
        raise ValueError('reordered prediction, text or image drift')
    return choice(values)


def audit_run(scope,run,folder):
    receipt=verify(folder,['pixels.jsonl','clip.jsonl','batches.json'])
    p=receipt['protocol']
    if (p['parents']!=PINS or p['plan']!=PLAN or p['device']!='cpu' or p['weights']!=weights()
            or p['batch']!=BATCH or receipt['seal']['counts']!=COUNTS):
        raise ValueError('unexpected protocol')
    jobs=audit(scope,run)
    times=json.loads((folder/'batches.json').read_bytes())
    counts=[sum(COUNTS[k] for k in modes) for modes in (VARIANTS,PHOTOS)]
    if (len(times)!=sum((n+BATCH-1)//BATCH for n in counts)
            or not all(np.isfinite(t) and t>0 for t in times)):
        raise ValueError('timings')
    pred={k:{} for k in COUNTS}
    local={k:{} for k in VARIANTS}
    with (folder/'clip.jsonl').open() as f,tempfile.TemporaryFile('w+') as replay:
        rows=map(json.loads,f)
        for gen in (canvas_jobs(scope,run,jobs,replay),photo_jobs(scope,jobs)):
            for item,_,pair in gen:
                uid,mode=item['uid'],item['mode']
                if uid in pred[mode]:
                    raise ValueError('duplicate')
                row=next(rows,None)
                if row is None:
                    raise ValueError('missing')
                pred[mode][uid]=checked_score(row,item,pair)
                if mode in local:
                    local[mode][uid]=item['local']
        if next(rows,None) is not None or {k:len(v) for k,v in pred.items()}!=COUNTS:
            raise ValueError('coverage mismatch')
        replay.seek(0)
        pixels=defaultdict(dict)
        with (folder/'pixels.jsonl').open() as f:
            for a,b in zip(map(json.loads,f),map(json.loads,replay),strict=True):
                if a!=b or a['uid'] in pixels[a['origin']]:
                    raise ValueError('pixel trace mismatch')
                pixels[a['origin']][a['uid']]=a
    return jobs,pred,local,pixels,receipt


def norm(s):
    return ' '.join(s.lower().split())


def native_index(v,names,options):
    if set(names)!=set(options) or len(set(names))!=2:
        raise ValueError('semantic vocabulary drift')
    if v is None or v==-1:
        return -1
    if v not in (0,1):
        raise ValueError('nonbinary')
    return options.index(names[v])


def references(scope,run,questions,index,pixels):
    prompts=inputs(scope,'sympl_prompts.json')
    _,mapping=plan(scope)
    parent={}
    for key in ('layout','reproject','canvas'):
        base=(run if key=='canvas' else scope)/key
        seal=json.loads(checked(base/'seal.json',PINS[key]))
        digest=seal['files']['traces.json'] if key=='canvas' else seal['traces']
        traces=json.loads(checked(base/'traces.json',digest))
        if set(pixels[key])!={i for i,v in traces.items() if not v['failure']}:
            raise ValueError('missing pixel observations')
        results={}
        for i,r in traces.items():
            if r['failure']=='train_overlap':
                continue
            opts=list(map(norm,questions[i]['options']))
            if key=='canvas':
                names=list(labels(Scene(**mapping[i]['query'])))
            else:
                cat,actors=parse(prompts[i])
                names={'left_right':['on the left','on the right'],'visibility':['in front of','behind'],
                       'facing':list(actors[1:])}[cat]
                if names!=opts or index[i]['train_overlap']:
                    raise ValueError('S3a ordering')
            obs=pixels[key].get(i)
            if not obs:
                results[i]=dict(partition=-1,pixel=-1,continuous=-1)
                continue
            if obs['rgb']!=r['rgb_sha256'] or obs['two']!=(r['category']=='facing'):
                raise ValueError('render identity')
            out=dict(pixel=native_index(obs['answer'],names,opts))
            for m in ('partition','continuous'):
                v=r[m]
                out[m]=opts.index(v) if key=='canvas' and v is not None else native_index(v,names,opts)
            results[i]=out
        parent[key]=results
    return parent


def relation_scores(ids,methods,ref,index):
    y=np.array([ref[i] for i in ids])
    if not set(y)<={0,1}:
        raise ValueError('no reference')
    result,success={},{}
    groups=[index[i]['group'] for i in ids]
    for label,answers in methods.items():
        x=np.array([[answers[v][i] if answers[v][i] is not None else -1 for v in VARIANTS] for i in ids])
        original,rotated,swapped,both=x.T
        valid=(x>=0)
        hits=x==np.stack([y,y,1-y,1-y],axis=1)
        all_ok=hits.all(1)
        pair_ok=hits[:,0]&hits[:,2]
        success[label]=(hits[:,0],pair_ok,all_ok)
        result[label]=dict(correct=dict(zip(VARIANTS,hits.sum(0).tolist(),strict=True)),
            invalid=int((~valid).sum()),original_zero=int((original==0).sum()),
            rotation_same=int(((original==rotated)&(original>=0)).sum()),
            swap_changed=int(((original!=swapped)&valid[:,0]&valid[:,2]).sum()),
            paired=int(pair_ok.sum()),all_four=int(all_ok.sum()),
            balanced_accuracy=float(100*hits.mean()))
    delta={m:paired(groups,success['pixel'][j],success['clip'][j],np.ones(len(ids),bool))
           for j,m in enumerate(('original','paired','all_four'))}
    return dict(n=len(ids),groups=len(set(groups)),target_zero=int((y==0).sum()),scores=result,delta=delta)


def score(scope,run,folder,out):
    jobs,clip,local,pixels,receipt=audit_run(scope,run,folder)
    index,questions=(inputs(scope,name) for name in ('index.json','questions.json'))
    parent=references(scope,run,questions,index,pixels)
    clean=sorted(jobs)
    common=sorted(clip['original'])
    ref={i:parent['reproject'][i]['partition'] for i in common}
    methods=dict(pixel=local,clip=clip)
    relationship={}
    for name,ids in [('all',common),('one',[i for i in common if not pixels['reproject'][i]['two']]),
                     ('two',[i for i in common if pixels['reproject'][i]['two']])]:
        relationship[name]=relation_scores(ids,methods,ref,index)
    photo={i:dict(raw=clip['raw'][i],grid=clip['grid'][i],boxes=clip['boxes'].get(i,-1),
                 color=clip['original'].get(i,-1),**parent['reproject'][i]) for i in clean}
    gold=inputs(scope,'gold.json')
    native={}
    for k,ids in [('all',clean),('common',common)]:
        groups=defaultdict(list)
        for uid in ids:
            groups[k].append(uid)
            groups[k+'/'+index[uid]['sympl']].append(uid)
        for label,selected in groups.items():
            row=table(selected,index,photo,gold,('color','raw','grid','boxes','pixel','partition','continuous'))
            row['effects_vs_raw']=table(selected,index,photo,gold,('raw','grid','boxes'))['delta']
            native[label]=row
    origins={}
    for k,rows in parent.items():
        for ds in ('3DSRBench','HSSD'):
            ids=sorted(i for i in rows if index[i]['dataset']==ds)
            if not ids:
                continue
            rendered=[i for i in ids if i in pixels[k]]
            row=table(ids,index,rows,gold,('pixel','partition','continuous'))
            valid=[i for i in rendered if rows[i]['partition']!=-1]
            row.update(rendered=len(rendered),references=len(valid),
                       equal=sum(rows[i]['partition']==rows[i]['pixel'] for i in valid),
                       unknown=sum(rows[i]['pixel']==-1 for i in rendered))
            origins[k+'/'+ds]=row
    out.mkdir(parents=True)
    summary=write(out/'summary.json',dict(origins=origins,relationship=relationship,native=native))
    print(write(out/'audit.json',dict(receipt=receipt,summary=summary,scorer=sha(Path(__file__)),
               bootstrap=dict(draws=10000,seed=SEED),evidence_verified=False)))


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
