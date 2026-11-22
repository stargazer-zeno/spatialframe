"""Evaluate cyclic option-order pooling for the frozen native RL and SFT policies.

Usage: native_rl_option_order.py OUTPUT prepare|infer|report [RL|SFT] [SEED].
Original-order scores are identity-checked, all other orders are actual forwards;
output all rotation logits, official circular scores and pooled semantic predictions.
"""
import argparse
from collections import defaultdict
from pathlib import Path

from annotation.native_official import rotated, score
from native_answer_rl import DATA, SEEDS, forward, model_and_processor, read, read_jsonl, sha256, write_json, write_jsonl
from native_four_choice_rl import PREVIOUS, RELEASE
from mirrorframe.evaluate import bootstrap


def aligned(values,shift):
    n=len(values)
    return [values[(i-shift)%n] for i in range(n)]


def prepare(run):
    run.mkdir(parents=True,exist_ok=False)
    write_json(run/'protocol.json',dict(method='equal mean of all circularly reordered raw letter logits, mapped to original option identities',
              tie='first original option',route='frozen original-question routing and identical pixels for every rotation',
              seeds=SEEDS,checkpoints=['RL','SFT'],runner_sha256=sha256(Path(__file__)),
              val_sha256=read(RELEASE/'bindings.json')['val_views.jsonl']))


def infer(run,arm,seed):
    import torch
    name=f'{arm}_{seed}'
    identity=read(RELEASE/'audit.json')['models'][name]
    adapter=PREVIOUS/name/'adapter'
    assert sha256(adapter/'adapter_model.safetensors')==identity['sha256']
    assert sha256(RELEASE/(name+'.jsonl'))==identity['predictions_sha256']
    cfg=read(run/'protocol.json')
    assert sha256(PREVIOUS/'val_views.jsonl')==cfg['val_sha256'] and cfg['runner_sha256']==sha256(Path(__file__))
    views=read_jsonl(PREVIOUS/'val_views.jsonl')
    base=read_jsonl(RELEASE/(name+'.jsonl'))
    model,proc=model_and_processor(adapter)
    out=run/name
    out.mkdir()
    import json
    with torch.inference_mode(),(out/'rotations.jsonl').open('x') as log:
        for row,prior in zip(views,base,strict=True):
            assert row['id']==prior['id'] and sha256(row['image'])==row['image_sha256']
            for shift in range(len(row['options'])):
                opts=rotated(row['options'],shift)
                if shift==0:assert opts==row['options']
                vals=forward(model,proc,dict(row,options=opts)).tolist() if shift else prior['logits']
                rec=dict(id=row['id'],shift=shift,options=opts,logits=vals,prediction='ABCD'[vals.index(max(vals))])
                print(json.dumps(rec),file=log,flush=True)
    raw=read_jsonl(out/'rotations.jsonl')
    grouped=defaultdict(list)
    for r in raw:grouped[r['id']].append(r)
    pooled=[]
    for row in views:
        group=grouped[row['id']]
        assert [x['shift'] for x in group]==list(range(len(row['options'])))
        values=[sum(v)/len(group) for v in zip(*(aligned(x['logits'],x['shift']) for x in group),strict=True)]
        pooled.append(dict(id=row['id'],shift=0,logits=values,prediction='ABCD'[values.index(max(values))]))
    write_jsonl(out/'predictions.jsonl',pooled)
    gold=read_jsonl(DATA/'val_gold.jsonl')
    write_json(out/'scores.json',dict(original=score(gold,base),pooled=score(gold,pooled),
        circular=score(gold,raw,circular=True),original_reused=len(views),new_forwards=len(raw)-len(views)))


def report(run):
    gold=read_jsonl(DATA/'val_gold.jsonl')
    sources={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    paired=defaultdict(lambda:defaultdict(list))
    summary={}
    for seed in SEEDS:
        vectors={}
        for arm in ('RL','SFT'):
            name=f'{arm}_{seed}'
            prior=read_jsonl(RELEASE/(name+'.jsonl'))
            pooled=read_jsonl(run/name/'predictions.jsonl')
            summary[name]=read(run/name/'scores.json')
            for suffix,preds in [('original',prior),('pooled',pooled)]:
                assert [r['id'] for r in preds]==[g['id'] for g in gold]
                vectors[arm+suffix]=[int(r['prediction']==g['answer']) for r,g in zip(preds,gold,strict=True)]
        for b in ('RLoriginal','SFTpooled','SFToriginal'):
            for g,a,c in zip(gold,vectors['RLpooled'],vectors[b],strict=True):
                paired[b][g['id']].append(a-c)
    intervals={}
    for b,ds in paired.items():
        groups=defaultdict(list)
        for ident,d in ds.items():groups[sources[ident]].append(sum(d)/len(d))
        intervals[b]=bootstrap(groups)
    write_json(run/'metrics.json',dict(arms=summary,rl_pooled_difference_ci95=intervals))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('stage',choices=['prepare','infer','report'])
    p.add_argument('arm',choices=['RL','SFT'],nargs='?')
    p.add_argument('seed',type=int,choices=SEEDS,nargs='?')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.run)
    elif a.stage=='report':report(a.run)
    elif a.arm and a.seed:infer(a.run,a.arm,a.seed)
    else:p.error('infer requires arm and seed')
