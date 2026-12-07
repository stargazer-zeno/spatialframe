"""Replay seven P1a components with physically evaluated cyclic views.

Run with the direct run path and a seed. Re-index the full matrix of physical
forwards for each outer public ordering, rerun routing and numerical readout,
then seal all answers. No answers or annotations are read here.
"""
import json
from pathlib import Path
import sys

import numpy as np
from mirrorframe import native_gain_gate as gate
from native_semantic_evidence import semantic_axes,text_body
from run_native_joint_evidence import OLD
from paper_p1_direct import INPUT,digest,save
from paper_p1_evidence import read


def aligned(scores,shift):
    # For outer shift s, inner rotation t was physically run at (s+t) mod n.
    return gate.rotations(list(scores[shift:])+list(scores[:shift]))


def decisions(item,record,cropped,policy,base):
    opts=item['options']; n=len(opts)
    raw=[x['direct'] for x in record['values']]
    marked=[x['marked'] for x in record['values']]
    crop=[r['logits'] for r in cropped['scores']] or raw
    results=[]
    for shift in range(n):
        order=[(i+shift)%n for i in range(n)]
        txt=[text_body(opts[i]) for i in order]
        direct=aligned(raw,shift)
        direct_idx=gate.public_raw_choice(direct,txt)
        observed=aligned(marked,shift) if item['observation'] else None
        visual=gate.predict_one(policy,direct,lambda:observed,raw_choice=direct_idx)
        bare=aligned(crop,shift) if item['observation'] else None
        unmarked=gate.predict_one(policy,direct,lambda:bare,raw_choice=direct_idx)
        assert visual.request==unmarked.request
        init=visual.pred
        if record['side']:
            _,sides,_=semantic_axes([opts[i] for i in order])
            side=1 if record['side']=='left' else -1
            indexes=np.flatnonzero(sides==side)
            assert len(indexes)==1
            init=int(indexes[0])
        if record['match'] is not None: init=order.index(record['match'])
        forced=init if record['route'] or observed is None else gate.public_raw_choice(observed,txt)
        pred={'Base':base['results'][shift]['slot'],'SFT-Single':int(np.argmax(raw[shift])),
              'SFT-Cyclic':direct_idx,'RO':unmarked.pred,'R-Marked':visual.pred,
              'Init':init,'Always-Call':forced}
        if shift==0: assert (init,visual.pred)==(record['init'],record['geo_zero'])
        results.append({k:order[v] for k,v in pred.items()})
    return {k:[r[k] for r in results] for k in results[0]}


def main(run,seed):
    policy=gate.Policy.from_dict(read(OLD/str(seed)/'policy.json'))
    seals={name:read(path) for name,path in {
        'crop':run/'crop'/str(seed)/'seal.json','bank':run/'ablation_inputs/seal.json',
        'base':run/'4B/seal.json'}.items()}
    for split in ('dev','test'):
        items=read(INPUT/(split+'.json')); folder=run/'crop'/str(seed)
        bankpath=run/'ablation_inputs'/str(seed)/(split+'.json')
        assert digest(bankpath)==seals['bank'][str(bankpath.relative_to(run))]
        bank=read(bankpath);out=[]
        for item,rec in zip(items,bank,strict=True):
            key=item['id'];cp=folder/split/(key+'.json');bp=run/'4B'/split/(key+'.json')
            assert digest(cp)==seals['crop'][str(cp.relative_to(folder))]
            assert digest(bp)==seals['base']['files'][str(bp.relative_to(run))]
            assert key==rec['id']
            out.append(dict(id=key,predictions=decisions(item,rec,read(cp),policy,read(bp)),
                            request=rec['route'],available=bool(item['observation'])))
        save(run/'ablations'/str(seed)/(split+'.json'),out)
    folder=run/'ablations'/str(seed)
    save(folder/'seal.json',{n:digest(folder/(n+'.json')) for n in ('dev','test')})


if __name__=='__main__': main(Path(sys.argv[1]),int(sys.argv[2]))
