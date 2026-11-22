"""Run and verify the public animal-only RL deployment policy on frozen tool views.

Usage: replay_native_domain_policy.py RUN human|animal|verify [SEED]. The human
checkpoint is shared across seeds. Each worker reads the domain and options alone
to choose its subset and calls the actual answerer on the bound original/crop.
"""
import argparse
from pathlib import Path
import json

from native_answer_rl import DATA, INIT, SEEDS, TOOL, forward, model_and_processor, read, read_jsonl, score, sha256, write_json, write_jsonl
from native_four_choice_rl import PREVIOUS, RELEASE


def inputs():
    manifest=Path('artifacts/runs/native_tool_val_20261121T024424Z_pengxingchen-91/packet.jsonl')
    assert sha256(manifest)==read(TOOL/'protocol.json')['packet_sha256']
    assert sha256(PREVIOUS/'val_views.jsonl')==read(RELEASE/'bindings.json')['val_views.jsonl']
    domain={r['id']:r['category'] for r in read_jsonl(manifest)}
    rows=read_jsonl(PREVIOUS/'val_views.jsonl')
    assert set(domain)=={r['id'] for r in rows} and set(domain.values())=={'human','animal'}
    return rows,domain


def run_part(out,category,seed):
    import torch
    views,domain=inputs()
    adapter=INIT if category=='human' else PREVIOUS/f'RL_{seed}'/'adapter'
    expected=(read(PREVIOUS/'protocol.json')['adapter_sha256'] if category=='human'
              else read(RELEASE/'audit.json')['models'][f'RL_{seed}']['sha256'])
    assert sha256(adapter/'adapter_model.safetensors')==expected
    model,proc=model_and_processor(adapter)
    name='human' if category=='human' else f'animal_{seed}'
    out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode(), (out/(name+'.jsonl')).open('x') as log:
        for row in views:
            if domain[row['id']]!=category:continue
            assert sha256(row['image'])==row['image_sha256']
            values=forward(model,proc,row).tolist()
            print(json.dumps(dict(id=row['id'],logits=values,prediction='ABCD'[values.index(max(values))],shift=0)),file=log,flush=True)


def verify(out):
    rows,domain=inputs()
    gold=read_jsonl(DATA/'val_gold.jsonl')
    human=read_jsonl(out/'human.jsonl')
    assert len(human)==363
    summary={}
    for seed in SEEDS:
        animals=read_jsonl(out/f'animal_{seed}.jsonl')
        assert len(animals)==193
        got={x['id']:x for x in [*human,*animals]}
        assert len(got)==556
        old=read_jsonl(RELEASE/f'RL_{seed}.jsonl')
        max_error=0.
        for r,b in zip(rows,old,strict=True):
            ident=r['id']
            assert ident==b['id']
            reference=b['logits'] if domain[ident]=='animal' else r['reference']
            error=max(abs(x-y) for x,y in zip(reference,got[ident]['logits'],strict=True))
            max_error=max(max_error,error)
            assert got[ident]['prediction']=='ABCD'[reference.index(max(reference))]
        counts=score(gold,list(got.values()))
        summary[seed]=dict(counts=counts,max_logit_error=max_error)
    write_json(out/'scores.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('stage',choices=['human','animal','verify'])
    p.add_argument('seed',nargs='?',type=int,choices=SEEDS)
    a=p.parse_args()
    if a.stage=='verify':verify(a.out)
    elif a.stage=='animal' and a.seed is None:p.error('animal stage needs a seed')
    else:run_part(a.out,a.stage,a.seed)
