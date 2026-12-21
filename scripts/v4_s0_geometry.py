"""Inspect v3 candidates, polarity and parser dependence (E04–E07). Pass a new OUTPUT.

Read sealed expert rows and SHA-checked detection caches, without loading a VLM.
Entity alternatives use only the reference and target slots of binary 3DSR questions.
"""
import collections
import itertools
import math
import sys
from pathlib import Path
import numpy as np
from v4_s0_replay import inputs, read, write, s, LR, FRONT
from v3_s2_build_corpus import Inputs
from mirrorframe.spatial_grammar_v3 import parse_spatial_query


def project(ref, target, relation):
    theta = ref['fusion']['mu_fuse']
    if theta is None or ref['fusion']['sigma_theta'] is None:
        return None
    dx,_,dz = np.subtract(target['p'],ref['p'])
    c,sn = math.cos(theta),math.sin(theta)
    h = c*dx-sn*dz if relation=='REL_LR' else -sn*dx-c*dz
    return int(h<0)


def unmasked_margin(spec, cache, pairs):
    if not pairs:
        return None
    i,j = pairs[0][:2]
    a,b = (cache['objects'][idx] for idx in (i,j))
    theta = a['fusion']['mu_fuse']
    c,sn = math.cos(theta),math.sin(theta)
    axes = np.array([[-c,0,sn],[-sn,0,-c]])
    x,y = axes @ np.subtract(b['p'],a['p'])
    axis = int(spec.relation=='REL_VIS')
    variance = np.square(axes[axis]) @ (np.square(a['sigma_p'])+np.square(b['sigma_p']))
    sigma = math.sqrt(variance+((x if axis else y)*a['fusion']['sigma_theta'])**2)
    return math.erf(abs(y if axis else x)/max(math.sqrt(2)*sigma,1e-10))


def candidates(spec, cache):
    det,obs = cache['detections'],cache['objects']
    ref,target = spec.ref_entity,spec.target_entities[0]
    pairs = []
    for i,j in itertools.product(det.get(ref,[])[:3],det.get(target,[])[:3]):
        if i==j or obs[i]['box']==obs[j]['box']:
            continue
        ans = project(obs[i],obs[j],spec.relation)
        if ans is not None:
            pairs.append([i,j,ans,float(obs[i]['score']*obs[j]['score'])])
    return sorted(pairs,key=lambda r:-r[3])[:8]


def candidate_stats(rows, gold, k):
    records = []
    for r in rows:
        pairs = r['pairs'][:k]
        if not pairs:
            continue
        target = gold[r['id']]['answer_index']
        counts = collections.Counter(p[2] for p in pairs)
        first = pairs[0][2]
        # Equal count or equal weight resolves to the first (highest product) candidate.
        vote = int(counts[1]>counts[0]) if counts[1]!=counts[0] else first
        w = sum((2*a-1)*p for _,_,a,p in pairs)
        records.append((r,first==target,vote==target,(int(w>0) if w else first)==target,
                        target in counts,len(counts)==1,counts[first]/len(pairs)))
    total=len(rows)
    result=dict(n=total,available=len(records),first=sum(int(x[1]) for x in records),
                vote=sum(int(x[2]) for x in records),weighted=sum(int(x[3]) for x in records),
                oracle=sum(int(x[4]) for x in records))
    for group,test in [('singleton',lambda r:len(r[0]['pairs'][:k])==1),
                       ('agree',lambda r:len(r[0]['pairs'][:k])>1 and r[5]),
                       ('conflict',lambda r:not r[5])]:
        g=[x for x in records if test(x)]
        result[group] = dict(n=len(g),correct=sum(int(x[1]) for x in g))
    g = [x for x in records if len(x[0]['pairs'][:k])>1]
    result['auc'] = {}
    for name,fn in [('agreement',lambda x:x[6]),('few_candidates',lambda x:-len(x[0]['pairs'][:k])),
                    ('v3_margin',lambda x:x[0]['margin']),('raw_margin',lambda x:x[0]['unmasked']),('confidence',lambda x:x[0]['pairs'][0][3])]:
        pos,neg = [np.array([fn(x) for x in g if bool(x[1])==flag]) for flag in (True,False)]
        result['auc'][name] = (float(((pos[:,None]>neg)+.5*(pos[:,None]==neg)).mean())
                               if len(pos) and len(neg) else None)
    return result


def polarity(gold, lookup):
    sample = read(s.S3/'blind/sample.json')['ids']
    if len(set(sample))!=300:
        raise ValueError('fault sample')
    records = []
    for u in sample:
        a,b = [lookup[u+'-'+k]['proposal'] for k in ('clean','azimuth_180')]
        if a is None:
            raise ValueError('missing clean proposal')
        records.append(dict(id=u,clean=a,flip=b,n=len(lookup[u+'-clean']['options'])))
    report={}
    for n in sorted(set([0]+[r['n'] for r in records])):
        c=collections.Counter()
        for r in records:
            if n and r['n']!=n:
                continue
            y=gold[r['id']]['answer_index']
            a,b = r['clean'],r['flip']
            c.update(n=1,clean=int(a==y),flip=int(b==y),oracle=int(y in (a,b)),
                     recovered=int(a!=y and b==y),lost=int(a==y and b!=y))
        report[str(n)]=dict(c)
    return records,report


def diagnose(out):
    out.mkdir(exist_ok=False,parents=True)
    public,gold,axes = inputs()
    eval_rows = read(s.S2/'eval.json')
    by_id = {x['id']:x for x in eval_rows+read(s.S3/'blind/faults.json')}
    ids = read(s.S3/'blind/order.json')
    counts = collections.defaultdict(collections.Counter)
    changes = []
    for i in axes['Micro9349']:
        r = by_id[ids[i]]
        item = public[r['parent']]
        spec = parse_spatial_query(item)
        ablated = parse_spatial_query(dict(question=item['question'],options=item['options'],
                                            benchmark='',subset=''))
        if (r['frame'],r['relation'])!=(spec.frame,spec.relation):
            raise ValueError('v3 parse drift')
        f = spec.frame!=ablated.frame
        p = spec.relation!=ablated.relation
        if spec!=ablated:
            changes.append(dict(id=r['parent'],frame=[spec.frame,ablated.frame],
                                relation=[spec.relation,ablated.relation]))
        for key in ('all',item['benchmark']):
            counts[key].update(n=1,frame=int(f),relation=int(p),either=int(f or p),spec=int(spec!=ablated))
    write(out/'metadata_changes.json',changes)
    records,flip = polarity(gold,by_id)
    write(out/'polarity.json',records)
    print('E06',flip,'E07',counts['all'],flush=True)
    data = Inputs()
    rows = []
    for key in (LR,FRONT):
        for i in axes[key]:
            r = by_id[ids[i]]
            item = public[r['parent']]
            spec = parse_spatial_query(item)
            if len(spec.target_entities)!=1 or spec.relation not in ('REL_LR','REL_VIS'):
                raise ValueError('unsupported question')
            cache = data.geometry(item)
            pairs = candidates(spec,cache)
            raw = unmasked_margin(spec,cache,pairs)
            if (pairs[0][2] if pairs else None)!=r['proposal']:
                raise ValueError('unmatched leading candidate')
            if raw is not None and 'multi_instance_ambiguous' not in r['flags']:
                np.testing.assert_allclose(raw,r['margin'],atol=1e-8)
            rows.append(dict(id=r['parent'],category=key,pairs=pairs,proposal=r['proposal'],unmasked=raw,
                             flags=r['flags'],margin=r['margin']))
    write(out/'candidates.json',rows)
    result = {}
    for key in (LR,FRONT,'both','ambiguous'):
        part = [r for r in rows if key in (r['category'],'both') or
                (key=='ambiguous' and 'multi_instance_ambiguous' in r['flags'])]
        result[key]={str(k):candidate_stats(part,gold,k) for k in (1,3,8)}
        result[key]['different_first'] = sum(bool(r['pairs']) and r['pairs'][0][2]!=r['proposal'] for r in part)
    write(out/'geometry.json',dict(E04_E05=result,E06=flip,E07=counts))
    print(result['both'],flush=True)


if __name__=='__main__':
    diagnose(Path(sys.argv[1]))
