"""Select and replay AV2 rechecks on the sealed public dev observations.

Usage: AV2_RUN RUN. Recompute the analytical answer after each selected change,
recording detector and OA calls and timing separately. Does not read answers.
"""
from copy import deepcopy
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np

from mirrorframe.av2_input_v4 import parse,solve
from mirrorframe.verification_v4 import binary_channel,gain,allocate
from v4_s1_packet import read,save
from v4_s1_verify import filehash,require

ACTIONS=('viewer','mirror','target')
QUOTA=24


def fault_gain(risks):
    """Model each fault as an independent sign reversal with a noisy binary check."""
    p=np.array(risks,float)
    states=np.array(list(product((0,1),repeat=len(p))))
    mass=np.prod(np.where(states,p,1-p),axis=1)
    signs=states.sum(axis=1)%2
    return [gain(mass,signs,binary_channel(bit)) for bit in states.T]


def scores(q,o):
    if not q.body:
        return {}
    dx=o['rings'][q.target][0]-o['rings'][q.viewer][0]
    values=solve(q,o,['left','right'])
    mode=values['mode']
    def box_risk(name):
        k=o['match'][name]
        if k is None:
            return .47 if name==q.viewer else .25
        d=o['dets'][k]
        x,y=o['rings'][name]
        a,b,c,e=d['box']
        distance=math.hypot((x-(a+c)/2)/(c-a),(y-(b+e)/2)/(e-b))
        return min(.42,.015+.13*(1-d['score'])+.55*distance**2)
    risk=[box_risk(q.viewer),0.,box_risk(q.target)]
    if mode=='no_viewer':
        margin=0.
    else:
        if mode=='both':
            w,h=o['size']
            f=.85*w
            def point(name):
                box=o['dets'][o['match'][name]]['box']
                return np.array([o['rings'][name][0]-w/2,f])/(box[3]-box[1])
            d=point(q.viewer)-point(q.target)
            margin=abs(values['scores']['ray_height'])/max(1e-9,np.linalg.norm(d))
        else:
            margin=abs(values['scores']['heading']/dx)
        p=np.asarray(o['oa']['p_oa'])
        angles=np.deg2rad(np.arange(360))
        r=abs(p@np.exp(1j*angles))/p.sum()
        risk[1]=min(.46,.018+.32*(1-r)+.18*(1-margin)**3)
    ig=dict(zip(ACTIONS,fault_gain(risk)))
    allowed=['viewer','target'] if mode=='no_viewer' else list(ACTIONS)
    return {k:dict(info=ig[k],margin=-margin,risk=risk[ACTIONS.index(k)]) for k in allowed}


def plan(features,quota=QUOTA):
    result={}
    for method in ('info','margin','risk','random'):
        used=[[] for r in features]
        rng=np.random.default_rng(20261227)
        for key in ACTIONS:
            # The mirror was captured at the original box. Never reuse it on
            # a relocalized observer. Target verification is independent.
            indices=[i for i,r in enumerate(features) if key in r and
                     not (key=='mirror' and 'viewer' in used[i])]
            priority={i:rng.random() if method=='random' else features[i][key][method] for i in indices}
            for i in allocate(indices,priority,quota):
                used[i].append(key)
        result[method]=used
    return result


def counterfactual(q,o,options,steps,bank,missing_only=False):
    if len(steps)>2 or len(set(steps))!=len(steps) or {'mirror','viewer'}<=set(steps):
        raise ValueError('invalid or stale probe')
    state=deepcopy(o)
    det=oa=0
    duration=0.
    for action in steps:
        if action=='mirror':
            check=bank['mirrored']
            oa+=1
            duration+=check['oa_sec']
            # Circular midpoint with the horizontal reflection undone.
            theta=-math.radians(check['oa']['azimuth_deg'])
            state['yaw']+=.5*math.remainder(theta-state['yaw'],2*math.pi)
        else:
            name=q.viewer if action=='viewer' else q.target
            check=bank['local'][name]
            k=check['best']
            det+=1
            oa+=int(check['oa'] is not None)
            duration+=check['detect_sec']+check['oa_sec']
            if k is None or (missing_only and state['match'][name] is not None):
                continue
            if action=='viewer':
                state['yaw']=math.radians(check['oa']['azimuth_deg'])
            state['match'][name]=len(state['dets'])
            state['dets'].append(check['dets'][k])
    output=solve(q,state,options)
    return dict(y=output['pred']['ray_height'],steps=steps,det=det,oa=oa,sec=duration,
                mode=output['mode'],match={k:state['dets'][i]['box'] if i is not None else None
                                           for k,i in state['match'].items() if k in (q.viewer,q.target)})


def replay(av,run):
    source=av/'cohort/dev.public.json'
    initial=av/'dev/observations.json'
    manifest=read(run/'probe_manifest.json')
    pin=read(Path('reports/v4_av2_pilot/predictions.json'))
    require(filehash(source)==manifest['input']==pin['input'] and
            filehash(initial)==manifest['initial']==pin['files']['observations.json'],'unsealed observations')
    require(filehash(av/'dev/predictions.json')==pin['files']['predictions.json'],'original solver')
    base=read(av/'dev/predictions.json')
    rows=read(source)
    obs=read(initial)
    queries=[parse(r['question']) for r in rows]
    features=[scores(q,obs[r['image_sha256']]) for q,r in zip(queries,rows)]
    schedule=plan(features)
    save(run/'av_schedule.json',schedule)
    bank={}
    for name,h in manifest['files'].items():
        path=run/'probes'/name
        require(filehash(path)==h,'bad probe')
        bank[path.stem]=read(path)
    results=[]
    for i,(q,r) in enumerate(zip(queries,rows)):
        sha=r['image_sha256']
        o=obs[sha]
        available=features[i]
        plans=dict(none=[],viewer=['viewer'],target=['target'],mirror=['mirror'],
                   local=['viewer','target'],mirror_target=['mirror','target'],
                   missing=[a for a,n in [('viewer',q.viewer),('target',q.target)] if o['match'][n] is None],
                   **{k:v[i] for k,v in schedule.items()})
        decisions={m:counterfactual(q,o,r['options'],[a for a in actions if a in available],bank[sha])
                   for m,actions in plans.items()}
        require(decisions['none']['y']==base[r['id']]['pred']['ray_height'],'base drift')
        results.append(dict(id=r['id'],sha=sha,features=available,decisions=decisions))
    save(run/'av_decisions.json',results)
    print('AV2',len(results),filehash(run/'av_decisions.json'))


if __name__=='__main__':
    replay(*map(Path,sys.argv[1:]))
