"""Measure all-order consistency for the frozen starting point and animal-only RL.

Usage: native_domain_order_control.py ORDER_RUN NEW_OUTPUT. Performs actual
shifted Init forwards, reuses verified old RL/SFT rotations, then scores the
official all-orders-correct criterion and matched public-domain policies on val.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from annotation.native_official import rotated, score
from native_answer_rl import DATA, INIT, SEEDS, forward, model_and_processor, read, read_jsonl, sha256, write_json
from replay_native_domain_policy import inputs
from mirrorframe.evaluate import bootstrap


def main(orders,out):
    import torch
    rows,domain=inputs()
    gold=read_jsonl(DATA/'val_gold.jsonl')
    source={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    model,proc=model_and_processor(INIT)
    out.mkdir(parents=True,exist_ok=False)
    with torch.inference_mode(),(out/'init_rotations.jsonl').open('x') as log:
        for row in rows:
            assert sha256(row['image'])==row['image_sha256']
            for shift in range(len(row['options'])):
                opts=rotated(row['options'],shift)
                vec=forward(model,proc,dict(row,options=opts)).tolist() if shift else row['reference']
                print(json.dumps(dict(id=row['id'],shift=shift,options=opts,logits=vec,prediction='ABCD'[vec.index(max(vec))])),file=log,flush=True)
    initial=read_jsonl(out/'init_rotations.jsonl')
    result={'init':score(gold,initial,circular=True)}
    delta=defaultdict(lambda:defaultdict(list))
    for seed in SEEDS:
        arms={a:read_jsonl(orders/f'{a}_{seed}'/'rotations.jsonl') for a in ('RL','SFT')}
        for a in ('RL','SFT'):
            mixed=[]
            for i,r in zip(initial,arms[a],strict=True):
                assert (i['id'],i['shift'],i['options'])==(r['id'],r['shift'],r['options'])
                mixed.append(r if domain[i['id']]=='animal' else i)
            arms['animal_'+a]=mixed
        answers={}
        for a,stream in dict(init=initial,**arms).items():
            scores=score(gold,stream,circular=True)
            result[f'{a}_{seed}']=scores
            grouped=defaultdict(list)
            byid={r['id']:r for r in gold}
            for r in stream:
                g=byid[r['id']]
                grouped[r['id']].append(('ABCD'.index(r['prediction'])+r['shift'])%g['n']=='ABCD'.index(g['answer']))
            answers[a]={k:int(all(v)) for k,v in grouped.items()}
            assert sum(answers[a].values())==scores['correct']
        for a,b in [('RL','init'),('RL','SFT'),('animal_RL','init'),('animal_RL','animal_SFT')]:
            for g in gold:
                k=g['id']
                delta[a+'-'+b][k].append(answers[a][k]-answers[b][k])
    ci={}
    for pair,values in delta.items():
        groups=defaultdict(list)
        for ident,s in values.items():groups[source[ident]].append(sum(s)/len(s))
        ci[pair]=bootstrap(groups)
    write_json(out/'metrics.json',dict(circular=result,paired_ci95=ci,unit='556 questions; all orders correct, frozen original routing'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('orders',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    main(a.orders,a.out)
