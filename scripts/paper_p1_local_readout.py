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


def safe_prediction(options, direct, marked, observation):
    """Use local anatomy only with unanimous, independent cyclic visual support."""
    raw = gate.public_raw_choice(direct, [text_body(o) for o in options])
    if marked is None or not observation['available']:
        return raw
    target = None
    if observation['side']:
        sides = semantic_axes(options)[1].tolist()
        side = 1 if observation['side'] == 'left' else -1
        if sides.count(side) == 1:
            target = sides.index(side)
    if observation['match']:
        names = [anatomical_option(o) for o in options]
        if names.count(observation['match']) != 1:
            return raw
        matched = names.index(observation['match'])
        if target is not None and target != matched:
            return raw
        target = matched
    if target is None or any(observation.get(k) for k in ('low_confidence','owner_ambiguous','multi_limb_overlap','conflict')):
        return raw
    # Each row is a physically evaluated order realigned onto the outer axis.
    supported = marked.winners == (target,) and marked.features[2] == 1.0
    return target if supported else raw


def evaluate(run,seed):
    bank=run/'ablation_inputs'/str(seed)/'dev.json'
    assert digest(bank)==read(run/'ablation_inputs/seal.json')[str(bank.relative_to(run))]
    folder=run/'pure_local'
    seal=read(folder/'seal.json')
    model,proc,_=load_new_model(MODELS/'Qwen3.5-4B',UPSTREAM/str(seed)/'adapter')
    out=run/'pure_local_safe'/str(seed)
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
            idx=safe_prediction(opts,direct,aligned(marked,shift) if used else None,d)
            preds.append(order[idx])
        save(p,dict(id=key,requested=rec['route'],available=used,predictions=preds,marked_scores=marked,
                    observation_seconds=d['seconds'] if rec['route'] else 0,readout_seconds=time.perf_counter()-start))
    save(out/'seal.json',{p.name:digest(p) for p in sorted((out/'rows').glob('*.json'))})


if __name__=='__main__': evaluate(Path(sys.argv[1]),int(sys.argv[2]))
