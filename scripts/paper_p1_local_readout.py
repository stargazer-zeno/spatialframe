"""Evaluate frozen seed-specific Agent readouts on the pure-local dev observations.

Usage: paper_p1_local_readout.py RUN SEED. Blind cyclic marked-view inference,
matching original-view scores and fixed pre-call decisions. Seal before grading.
"""
from pathlib import Path
import sys
import time

import torch

from mirrorframe import native_gain_gate as gate
from native_chain_scores import load_new_model,rotations
from native_answer_rl import forward
from native_joint_evidence import anatomical_option
from native_semantic_evidence import text_body,semantic_axes
from paper_p1_ablate import aligned
from paper_p1_crop import UPSTREAM
from paper_p1_direct import MODELS,digest,save
from paper_p1_evidence import read,joint


def evaluate(run,seed):
    bank=run/'ablation_inputs'/str(seed)/'dev.json'
    assert digest(bank)==read(run/'ablation_inputs/seal.json')[str(bank.relative_to(run))]
    folder=run/'pure_local'
    seal=read(folder/'seal.json')
    model,proc,_=load_new_model(MODELS/'Qwen3.5-4B',UPSTREAM/str(seed)/'adapter')
    rules=gate.Policy.from_dict(read(joint.OLD/str(seed)/'policy.json'))
    out=folder/str(seed)
    for row,rec in zip(read(run/'dev.json'),read(bank),strict=True):
        key=row['id'];assert key==rec['id']
        obs=folder/'records'/(key+'.json');assert digest(obs)==seal[obs.name]
        d=read(obs);p=out/'rows'/(key+'.json')
        if p.exists(): continue
        start=time.perf_counter()
        used=bool(rec['route'] and d['available'])
        marked=[]
        if used:
            assert digest(Path(d['image']))==d['sha256']
            with torch.inference_mode():
                for shift,order,opts in rotations(row['options']):
                    marked.append(forward(model,proc,dict(image=d['image'],question=row['question'],options=opts,crop=d['crop'])).tolist())
        raw=[v['direct'] for v in rec['values']]
        preds=[]
        for shift,order,opts in rotations(row['options']):
            direct=aligned(raw,shift)
            raw_idx=gate.public_raw_choice(direct,[text_body(o) for o in opts])
            v=gate.predict_one(rules,direct,lambda:aligned(marked,shift) if used else None,raw_choice=raw_idx)
            idx=v.pred
            if used and d['side']:
                sides=semantic_axes(opts)[1].tolist()
                if sides.count(1 if d['side']=='left' else -1)==1: idx=sides.index(1 if d['side']=='left' else -1)
            if used and d['match']:
                names=[anatomical_option(o) for o in opts]
                if names.count(d['match'])==1:idx=names.index(d['match'])
            preds.append(order[idx])
        save(p,dict(id=key,requested=rec['route'],available=used,predictions=preds,marked_scores=marked,
                    observation_seconds=d['seconds'] if rec['route'] else 0,readout_seconds=time.perf_counter()-start))
    save(out/'seal.json',{p.name:digest(p) for p in sorted((out/'rows').glob('*.json'))})


if __name__=='__main__': evaluate(Path(sys.argv[1]),int(sys.argv[2]))
