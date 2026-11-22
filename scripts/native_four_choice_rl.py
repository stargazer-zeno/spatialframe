"""Train and compare four-choice answer specialists on the fixed native tool views.

Usage: native_four_choice_rl.py RUN prepare|train|evaluate|report [RL|CE] [SEED].
Two-choice predictions reuse the matching frozen SFT. Training and scoring use
separate releases; only the public option count selects the adapter.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

from native_answer_rl import DATA, SEEDS, forward, frozen_rows, model_and_processor, read, read_jsonl, score, sha256, write_json, write_jsonl
from mirrorframe.evaluate import bootstrap

PREVIOUS = Path('artifacts/runs/native_answer_rl_20261121T060227Z_pengxingchen-91')
RELEASE = Path('reports/native_answer_rl_v1')


def prepare(run):
    train = read_jsonl(PREVIOUS/'train_views.jsonl')
    val = read_jsonl(PREVIOUS/'val_views.jsonl')
    hashes = read(RELEASE/'bindings.json')
    for file in ('train_views.jsonl','val_views.jsonl'):
        assert sha256(PREVIOUS/file)==hashes[file]
    assert (len(train),len(val))==(2247,556)
    assert sum(len(r['options'])==4 for r in train)==674
    assert sum(len(r['options'])==4 for r in val)==140
    assert not {r['id'] for r in train}.intersection(r['id'] for r in val)
    run.mkdir(parents=True,exist_ok=False)
    write_json(run/'protocol.json',dict(train_sha256=hashes['train_views.jsonl'],val_sha256=hashes['val_views.jsonl'],
        route='len(options)==4; otherwise retain same-seed additional SFT',seeds=SEEDS,
        train_examples=674,epoch=1,group_size=4,warmup_steps=8,updates=169,lr=1e-5,temperature=1.0,
        rl_objective='negative expected official correctness summed over four actions',ce_objective='negative log probability of official letter',
        reference_penalty=0,threshold=.75,runner_sha256=sha256(Path(__file__)),selection='final checkpoint for every seed and method'))


def verified_adapter(seed):
    key=f'SFT_{seed}'
    adapter=PREVIOUS/key/'adapter'
    audit=read(RELEASE/'audit.json')['models'][key]
    assert sha256(adapter/'adapter_model.safetensors')==audit['sha256']
    assert sha256(RELEASE/(key+'.jsonl'))==audit['predictions_sha256']
    return adapter


def train(run,mode,seed):
    import torch
    from transformers import set_seed
    cfg=read(run/'protocol.json')
    assert sha256(PREVIOUS/'train_views.jsonl')==cfg['train_sha256']
    data=sorted((r for r in read_jsonl(PREVIOUS/'train_views.jsonl') if len(r['options'])==4),key=lambda r:r['id'])
    random.Random(seed).shuffle(data)
    targets={r['id']:'ABCD'.index(g['answer']) for r,g,_ in frozen_rows()}
    adapter=verified_adapter(seed)
    model,proc=model_and_processor(adapter,True)
    set_seed(seed)
    named={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert named and all('language_model' in n and 'lora_' in n for n in named)
    probe=next(p for n,p in named.items() if 'lora_B' in n)
    initial=probe.detach().clone()
    opt=torch.optim.AdamW(named.values(),lr=cfg['lr'],weight_decay=0)
    out=run/f'{mode}_{seed}'
    out.mkdir()
    start=time.monotonic()
    with (out/'trajectory.jsonl').open('x') as trace,(out/'steps.jsonl').open('x') as log:
        for offset in range(0,len(data),4):
            group=data[offset:offset+4]
            step=offset//4+1
            for row in group:
                assert sha256(row['image'])==row['image_sha256']
                logits=forward(model,proc,row)
                logp=logits.log_softmax(0)
                target=targets[row['id']]
                reward=logp[target].exp()
                loss=-reward if mode=='RL' else -logp[target]
                (loss/len(group)).backward()
                print(json.dumps(dict(id=row['id'],step=step,logits=logits.detach().tolist(),target=target,
                    expected_reward=reward.item(),loss=loss.item())),file=trace)
            lr=cfg['lr']*min(step/8,(cfg['updates']-step+1)/(cfg['updates']-8))
            opt.param_groups[0]['lr']=lr
            norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True))
            opt.step()
            opt.zero_grad(set_to_none=True)
            print(json.dumps(dict(step=step,samples=offset+len(group),norm=norm,lr=lr,seconds=time.monotonic()-start)),file=log,flush=True)
            trace.flush()
    assert step==cfg['updates'] and (probe-initial).abs().max().item()>0
    model.save_pretrained(out/'adapter')
    model.eval()
    with torch.inference_mode():check=forward(model,proc,data[0]).tolist()
    write_json(out/'train.json',dict(steps=step,examples=len(data),seconds=time.monotonic()-start,
               initial_sha256=sha256(adapter/'adapter_model.safetensors'),weights_sha256=sha256(out/'adapter/adapter_model.safetensors'),
               probe_id=data[0]['id'],probe_logits=check,trainable_parameters=sum(p.numel() for p in named.values())))


def evaluate(run,mode,seed):
    import torch
    cfg=read(run/'protocol.json')
    assert sha256(PREVIOUS/'val_views.jsonl')==cfg['val_sha256']
    out=run/f'{mode}_{seed}'
    info=read(out/'train.json')
    assert info['weights_sha256']==sha256(out/'adapter/adapter_model.safetensors')
    verified_adapter(seed)
    base=read_jsonl(RELEASE/f'SFT_{seed}.jsonl')
    model,proc=model_and_processor(out/'adapter')
    with torch.inference_mode(), (out/'predictions.jsonl').open('x') as raw:
        q=next(r for r in read_jsonl(PREVIOUS/'train_views.jsonl') if r['id']==info['probe_id'])
        assert max(abs(a-b) for a,b in zip(info['probe_logits'],forward(model,proc,q).tolist(),strict=True))<1e-5
        for r,old in zip(read_jsonl(PREVIOUS/'val_views.jsonl'),base,strict=True):
            assert r['id']==old['id']
            four=len(r['options'])==4
            if four:
                assert sha256(r['image'])==r['image_sha256']
                values=forward(model,proc,r).tolist()
            else:values=old['logits']
            print(json.dumps(dict(id=r['id'],shift=0,specialist=four,logits=values,prediction='ABCD'[values.index(max(values))])),file=raw,flush=True)
    write_json(out/'score.json',score(read_jsonl(DATA/'val_gold.jsonl'),read_jsonl(out/'predictions.jsonl')))


def report(run):
    gold=read_jsonl(DATA/'val_gold.jsonl')
    views=read_jsonl(PREVIOUS/'val_views.jsonl')
    sources={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    counts={}
    changes={}
    clusters=defaultdict(lambda:defaultdict(list))
    raw=[]
    for seed in SEEDS:
        previous={k:read_jsonl(RELEASE/f'{k}_{seed}.jsonl') for k in ('RL','SFT')}
        new={k:read_jsonl(run/f'{k}_{seed}'/'predictions.jsonl') for k in ('RL','CE')}
        stats=defaultdict(list)
        for i,(g,r) in enumerate(zip(gold,views,strict=True)):
            assert all(v[i]['id']==g['id']==r['id'] for v in [*previous.values(),*new.values()])
            a,b,ref=previous['RL'][i]['logits'],previous['SFT'][i]['logits'],r['reference']
            four=len(r['options'])==4
            def mean(u,v):return [(x+y)/2 for x,y in zip(u,v,strict=True)]
            variants=dict(init=ref,old_rl=a,sft=b,rl_init_mix=mean(a,ref),rl_sft_mix=mean(a,b),
                four_rl_init=a if four else ref,four_rl_sft=a if four else b,four_mix_sft=mean(a,b) if four else b,
                new_rl=new['RL'][i]['logits'],new_ce=new['CE'][i]['logits'])
            predictions={k:'ABCD'[v.index(max(v))] for k,v in variants.items()}
            raw.append(dict(id=g['id'],seed=seed,answer=g['answer'],four=four,predictions=predictions))
            for k,v in predictions.items():stats[k].append(int(v==g['answer']))
        counts[seed]={k:sum(v) for k,v in stats.items()}
        for a,b in [('new_rl','old_rl'),('new_rl','sft'),('new_rl','new_ce'),('four_rl_sft','sft'),('four_rl_init','init')]:
            delta=[x-y for x,y in zip(stats[a],stats[b],strict=True)]
            k=a+'-'+b
            changes.setdefault(k,{})[seed]=dict(fixed=delta.count(1),broken=delta.count(-1))
            for g,d in zip(gold,delta,strict=True):clusters[k][g['id']].append(d)
    intervals={}
    for k,ds in clusters.items():
        by=defaultdict(list)
        for ident,values in ds.items():by[sources[ident]].append(sum(values)/len(values))
        intervals[k]=bootstrap(by)
    write_jsonl(run/'paired.jsonl',raw)
    write_json(run/'metrics.json',dict(counts=counts,changes=changes,ci95=intervals))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('stage',choices=['prepare','train','evaluate','report'])
    p.add_argument('arm',choices=['RL','CE'],nargs='?')
    p.add_argument('seed',type=int,choices=SEEDS,nargs='?')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.run)
    elif a.stage=='report':report(a.run)
    else:
        if a.arm is None or a.seed is None:p.error('arm and seed required')
        (train if a.stage=='train' else evaluate)(a.run,a.arm,a.seed)
