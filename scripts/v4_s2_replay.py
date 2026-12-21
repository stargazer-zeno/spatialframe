"""Replay hypothesis and query-conditioned acquisition rules on 3DSR observations.

Usage: RUN after v4_s2_views. Produce predictions and per-question probe traces
without reading scoring labels, model routing decisions or benchmark identifiers.
"""
import math
from pathlib import Path
import sys

import numpy as np

from mirrorframe.verification_v4 import (allocate,hypotheses,majority,norm,projection,
                                         visual_evidence)
from v4_s1_packet import read,save
from v4_s1_verify import require,filehash
from v4_av2_frames import lines

BUDGET=180
SEEDS=(20261227,20261228,20261229)
ACTIONS=('joint','mirror')


def schedules(arms,raw,ig):
    """Resolve quotas before opening the action bank. No charged probe for missing data."""
    n=len(raw)
    specs={'none':{},'all':{k:set(arms[k]) for k in ACTIONS}}
    for key in ACTIONS:
        specs[key]={key:set(arms[key])}
    for rule in ['info','margin',*[str(s) for s in SEEDS]]:
        rng=np.random.default_rng(int(rule)) if rule.isdigit() else None
        priorities={k:ig[k] if rule=='info' else -raw if rule=='margin' else rng.random(n)
                    for k in ACTIONS}
        for k in ACTIONS:
            specs[f'{rule}_{k}']={k:allocate(arms[k],priorities[k],BUDGET)}
        specs[rule]={k:specs[f'{rule}_{k}'][k] for k in ACTIONS}
    specs['best_one']={k:set() for k in ACTIONS}
    for i in range(n):
        keys=[k for k in ACTIONS if i in arms[k]]
        if keys:
            specs['best_one'][max(keys,key=lambda k:ig[k][i])].add(i)
    return specs


def baselines(r):
    pairs=r['pairs']
    keys=['first','vote3','vote8','weighted8','pair_prior']
    if not pairs:
        return dict.fromkeys(keys,-1)
    answers=[p[2] for p in pairs]
    w=[p[3] for p in pairs]
    return dict(first=answers[0],vote3=majority(answers[:3],np.ones(len(answers[:3]))),
        vote8=majority(answers,np.ones(len(answers))),weighted8=majority(answers,w),
        pair_prior=majority(answers[:4],np.square(w[:4])))


def decide(r,posterior,actions,bank):
    if posterior is None:
        require(not actions,'probe on absent input')
        return -1,None
    if len(set(actions))!=len(actions) or len(actions)>2:
        raise ValueError('probe budget')
    evidence=[]
    for action in actions:
        evidence.append((action,visual_evidence(action,bank[action],r['pairs'],r['objects'])))
    y,p,_=posterior.decide(evidence)
    return int(y),float(p)


def fresh(r,obs):
    """Simple controls that directly replace the leading pose or choose the best pair."""
    pairs=r['pairs']
    if not pairs:
        return dict(replace_pose=-1,replace_pair=-1,average_pose=-1)
    obj=r['objects']
    i,j,y,_=pairs[0]
    a,b=obj[str(i)],obj[str(j)]
    theta=a['fusion']['mu_fuse']
    flipped=-math.radians(obs['mirror']['azimuth_deg'])
    midpoint=theta+.5*math.remainder(flipped-theta,2*math.pi)
    index=0
    if len(pairs)>1:
        support=visual_evidence('joint',obs['joint'],pairs,obj)
        index=int(np.argmax(support))
    return dict(replace_pose=projection(a,b,r['relation'],flipped)[0],
                average_pose=projection(a,b,r['relation'],midpoint)[0],replace_pair=pairs[index][2])


def conditional(queries,posterior,arms,schedule,bank,first):
    second='mirror' if first=='joint' else 'joint'
    selected=schedule['info'][first]
    priority={}
    for i in arms[second]:
        evidence=[]
        if i in selected:
            r=queries[i]
            value=visual_evidence(first,bank[i][first],r['pairs'],r['objects'])
            evidence=[(first,value)]
        priority[i]=posterior[i].information(evidence)[second]
    return {first:selected,second:allocate(arms[second],priority,BUDGET)}


def replay(run):
    seal=read(run/'views_seal.json')
    require(filehash(run/'queries.json')==seal['inputs'] and
            filehash(run/'views.jsonl')==seal['observations'],'inputs')
    queries=read(run/'queries.json')
    posterior=[hypotheses(q['pairs'],q['objects'],q['relation']) for q in queries]
    info=[p.information() if p else {} for p in posterior]
    raw=np.array([q['raw'] if q['raw'] is not None else 0. for q in queries])
    arms={k:[i for i,d in enumerate(info) if k in d] for k in ACTIONS}
    ig={k:np.array([d.get(k,0.) for d in info]) for k in ACTIONS}
    schedule=schedules(arms,raw,ig)
    require(len(queries)==915 and len(arms['joint'])==639 and len(arms['mirror'])==901,'eligibility')
    save(run/'schedule.json',{k:{a:sorted(ix) for a,ix in actions.items()} for k,actions in schedule.items()})
    bank=lines(run/'views.jsonl')
    for first in ACTIONS:
        schedule['after_'+first]=conditional(queries,posterior,arms,schedule,bank,first)
    save(run/'conditional.json',{k:{a:sorted(ix) for a,ix in actions.items()}
                                  for k,actions in schedule.items() if k.startswith('after_')})
    results=[]
    for i,(r,p,obs) in enumerate(zip(queries,posterior,bank,strict=True)):
        require(r['id']==obs['id'] and all((obs[k] is not None)==(k in info[i]) for k in ACTIONS),
                'probe order or support')
        rules={}
        for key,selected in schedule.items():
            used=[k for k,ix in selected.items() if i in ix]
            choice,prob=decide(r,p,used,obs)
            rules[key]=dict(y=choice,p=prob,actions=used)
        if p:
            first=r['pairs'][0]
            a,b=[r['objects'][str(k)] for k in first[:2]]
            margin=projection(a,b,r['relation'],a['fusion']['mu_fuse'])[1]
            require(abs(margin-r['raw'])<1e-8,'unmasked margin')
        results.append(dict(id=r['id'],base={**baselines(r),**fresh(r,obs)},rules=rules,
            states=len(p.weights) if p else 0,gain=info[i],raw=r['raw']))
    save(run/'decisions.json',results)
    print('sealed',len(results),filehash(run/'decisions.json'))


if __name__=='__main__':
    replay(Path(sys.argv[1]))
