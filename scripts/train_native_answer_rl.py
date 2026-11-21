"""Run the native matched categorical RL/SFT experiment.

Usage: train_native_answer_rl.py RUN stage [--arm RL|SFT --seed N]. Stages
consume frozen train/val views, save train-only adapters, or score held-out val.
The controller runs separate processes so reload and GPU release are explicit.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from native_answer_rl import (BASE, DATA, INIT, SEEDS, TOOL, bounds, forward, frozen_rows,
                              model_and_processor, normalized_entropy, read, read_jsonl,
                              score, sha256, write_json, write_jsonl)
from mirrorframe.evaluate import bootstrap


def index(path):
    rows=read_jsonl(path)
    by={r['id']:r for r in rows}
    if len(by)!=len(rows):raise ValueError(f'Duplicate IDs in {path}')
    return by


def bind(run):
    import torch
    from PIL import Image
    protocol=read(run/'protocol.json')
    labels=frozen_rows()
    routes=index(run/'routes.jsonl')
    missing=[k for k,r in routes.items() if r['requested'] and not (run/'results'/(k+'.json')).is_file()]
    if missing:
        raise ValueError(f'{len(missing)} requested tool observations pending')
    m,proc=model_and_processor(INIT)
    views=[]
    for row,_,source in labels:
        ident=row['id']
        route=routes[ident]
        assert route['requested']==(normalized_entropy(route['logits'])>=protocol['threshold'])
        assert (row['question'],row['options'],source['image_sha256'])==(route['question'],route['options'],route['image_sha256'])
        view=dict(row,image_sha256=source['image_sha256'],requested=route['requested'],used=False,reference=route['logits'])
        if route['requested']:
            obs=read(run/'results'/(ident+'.json'))['observation']
            if obs['status']=='ok':
                assert sha256(obs['image'])==obs['proposed_image_sha256']
                with Image.open(row['image']) as im:crop=bounds(route,obs,run,im.size)
                view.update(image=obs['image'],crop=crop,image_sha256=obs['proposed_image_sha256'],used=True)
                with torch.inference_mode():view['reference']=forward(m,proc,view).tolist()
            else:view.update(failure=obs.get('failure'))
        views.append(view)
    assert len(views)==len(routes)==2247
    write_jsonl(run/'train_views.jsonl',views)
    raw=index(TOOL/'crop_predictions.jsonl')
    obs=index(TOOL/'observations.jsonl')
    logits=index(BASE/'sft.jsonl')
    val=[]
    for row in read_jsonl(DATA/'val_inputs.jsonl'):
        ident=row['id']
        request=normalized_entropy(logits[ident]['logits'])>=protocol['threshold']
        view=dict(row,image_sha256=obs[ident]['source_sha256'],requested=request,used=False,reference=logits[ident]['logits'])
        if request and raw[ident]['available']:
            view.update(image=obs[ident]['observation'],image_sha256=raw[ident]['marked_sha256'],
                        crop=raw[ident]['crop'],used=True,reference=raw[ident]['marked']['logits'])
        assert sha256(view['image'])==view['image_sha256']
        val.append(view)
    assert len(val)==556 and not ({r['id'] for r in views}&{r['id'] for r in val})
    write_jsonl(run/'val_views.jsonl',val)
    write_json(run/'bindings.json',{f:sha256(run/f) for f in ('train_views.jsonl','val_views.jsonl','protocol.json','routes.jsonl','packet.jsonl')})


def checked(run,name):
    if sha256(run/name)!=read(run/'bindings.json')[name]:raise ValueError('Changed '+name)
    return read_jsonl(run/name)


def train(run,arm,seed,smoke=False):
    import torch
    from transformers import set_seed
    from mirrorframe.pipeline_training import advantages
    from mirrorframe.answer_bandit_v2_train import objective
    cfg=read(run/'protocol.json')
    rows=sorted(checked(run,'train_views.jsonl'),key=lambda x:x['id'])
    random.Random(seed).shuffle(rows)
    if smoke:rows=rows[:8]
    out=run/('smoke' if smoke else f'{arm}_{seed}')
    out.mkdir()
    gold={r['id']:g['answer'] for r,g,_ in frozen_rows()}
    m,proc=model_and_processor(INIT,True)
    set_seed(seed)
    named={n:p for n,p in m.named_parameters() if p.requires_grad}
    assert named and all('language_model' in n and 'lora_' in n for n in named)
    name=next(n for n in named if 'lora_B' in n)
    initial=named[name].detach().clone()
    rng=torch.Generator(device='cpu').manual_seed(seed)
    steps=math.ceil(len(rows)/4)
    opt=torch.optim.AdamW(named.values(),lr=cfg['lr'],weight_decay=0)
    start=time.monotonic()
    with (out/'trajectory.jsonl').open('x') as trace,(out/'steps.jsonl').open('x') as log:
        for offset in range(0,len(rows),4):
            group=rows[offset:offset+4]
            step=offset//4+1
            for row in group:
                assert sha256(row['image'])==row['image_sha256']
                logits=forward(m,proc,row)
                ref=torch.tensor(row['reference'],device=logits.device).div(cfg['temperature']).log_softmax(0)
                cur=(logits/cfg['temperature']).log_softmax(0)
                if step==1 and (cur.detach()-ref).abs().max().item()>.15:
                    raise ValueError('Initial logits differ from frozen reference')
                target='ABCD'.index(gold[row['id']])
                record=dict(id=row['id'],step=step,target=target,logits=logits.detach().tolist())
                if arm=='RL':
                    old=cur.detach()
                    actions=torch.multinomial(old.exp().cpu(),cfg['actions'],replacement=True,generator=rng).tolist()
                    rewards=[int(a==target) for a in actions]
                    adv,std=advantages(rewards)
                    loss,_,kl=objective(cur,old,ref,actions,adv,cfg['beta'])
                    record.update(actions=actions,rewards=rewards,advantages=adv,std=std)
                else:
                    kl=(ref.exp()*(ref-cur)).sum()
                    loss=-cur[target]+cfg['beta']*kl
                assert torch.isfinite(loss)
                (loss/len(group)).backward()
                print(json.dumps(dict(record,loss=loss.item(),kl=kl.item())),file=trace)
            lr=cfg['lr']*min(step/cfg['warmup'],(steps-step+1)/max(1,steps-cfg['warmup']))
            opt.param_groups[0]['lr']=lr
            norm=float(torch.nn.utils.clip_grad_norm_(list(named.values()),1.,error_if_nonfinite=True))
            opt.step()
            opt.zero_grad(set_to_none=True)
            print(json.dumps(dict(step=step,samples=offset+len(group),norm=norm,lr=lr,seconds=time.monotonic()-start)),file=log,flush=True)
            trace.flush()
    assert float((named[name].detach()-initial).abs().max())>0
    m.save_pretrained(out/'adapter')
    m.eval()
    with torch.inference_mode():probe=forward(m,proc,rows[0]).tolist()
    write_json(out/'result.json',dict(arm=arm,seed=seed,steps=steps,samples=len(rows),seconds=time.monotonic()-start,
              initial_sha256=cfg['adapter_sha256'],weights_sha256=sha256(out/'adapter/adapter_model.safetensors'),
              order_sha256=__import__('hashlib').sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest(),
              probe_id=rows[0]['id'],probe=probe,peak_bytes=torch.cuda.max_memory_allocated()))


def evaluate(run,arm,seed,smoke=False):
    import torch
    out=run/('smoke' if smoke else f'{arm}_{seed}')
    info=read(out/'result.json')
    assert info['weights_sha256']==sha256(out/'adapter/adapter_model.safetensors')
    m,proc=model_and_processor(out/'adapter')
    with torch.inference_mode():
        sample=next(r for r in checked(run,'train_views.jsonl') if r['id']==info['probe_id'])
        actual=forward(m,proc,sample).tolist()
        assert max(abs(a-b) for a,b in zip(info['probe'],actual))<1e-5,'Reload mismatch'
        if smoke:return
        with (out/'predictions.jsonl').open('x') as log:
            for row in checked(run,'val_views.jsonl'):
                assert sha256(row['image'])==row['image_sha256']
                v=forward(m,proc,row).tolist()
                print(json.dumps(dict(id=row['id'],shift=0,logits=v,prediction='ABCD'[v.index(max(v))])),file=log,flush=True)
    write_json(out/'score.json',score(read_jsonl(DATA/'val_gold.jsonl'),read_jsonl(out/'predictions.jsonl')))


def report(run):
    val=checked(run,'val_views.jsonl')
    gold=read_jsonl(DATA/'val_gold.jsonl')
    src={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    init=[dict(id=r['id'],shift=0,prediction='ABCD'[r['reference'].index(max(r['reference']))]) for r in val]
    baseline=score(gold,init)
    assert baseline==read(TOOL/'metrics.json')['scores']['R']
    metrics={}
    deltas={k:defaultdict(list) for k in ('RL-Init','RL-SFT')}
    views=checked(run,'train_views.jsonl')
    labels={r['id']:'ABCD'.index(g['answer']) for r,g,_ in frozen_rows()}
    for seed in SEEDS:
        correct={}
        order=[]
        for arm in ('RL','SFT'):
            out=run/f'{arm}_{seed}'
            trajectory=read_jsonl(out/'trajectory.jsonl')
            ids=[x['id'] for x in trajectory]
            if arm=='RL':order=ids
            assert ids==order and len(set(ids))==len(ids)==len(views)==2247
            assert all(x['target']==labels[x['id']] for x in trajectory)
            assert all(x['step']==i//4+1 for i,x in enumerate(trajectory))
            if arm=='RL':
                assert all(x['rewards']==[int(a==x['target']) for a in x['actions']] and len(x['actions'])==8 for x in trajectory)
            info=read(out/'result.json')
            assert info['steps']==len(read_jsonl(out/'steps.jsonl'))==562 and info['initial_sha256']==read(run/'protocol.json')['adapter_sha256']
            preds=read_jsonl(out/'predictions.jsonl')
            assert all(x['prediction']=='ABCD'[x['logits'].index(max(x['logits']))] for x in preds)
            counts=score(gold,preds)
            assert counts==read(out/'score.json')
            metrics[f'{arm}_{seed}']=dict(counts=counts,training=info,variance_groups=sum(x.get('std',0)>0 for x in trajectory))
            correct[arm]=[x['prediction']==g['answer'] for x,g in zip(preds,gold,strict=True)]
        for i,g in enumerate(gold):
            for k,other in [('RL-Init',init[i]['prediction']==g['answer']),('RL-SFT',correct['SFT'][i])]:
                deltas[k][g['id']].append(int(correct['RL'][i])-int(other))
    comparisons={}
    for k,ds in deltas.items():
        groups=defaultdict(list)
        for ident,values in ds.items():groups[src[ident]].append(sum(values)/len(values))
        comparisons[k]=dict(mean_net_questions=sum(sum(v)/len(v) for v in ds.values()),ci95=bootstrap(groups,seed=20260920))
    write_json(run/'metrics.json',dict(init=baseline,arms=metrics,paired=comparisons,train_requested=sum(r['requested'] for r in views),train_used=sum(r['used'] for r in views)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('stage',choices=['bind','train','eval','report','smoke','smoke_eval'])
    parser.add_argument('--arm',choices=['RL','SFT'],default='RL')
    parser.add_argument('--seed',type=int,choices=SEEDS,default=SEEDS[0])
    a=parser.parse_args()
    if a.stage=='bind':bind(a.run)
    elif a.stage=='report':report(a.run)
    elif a.stage in ('smoke','train'):train(a.run,a.arm,a.seed,a.stage=='smoke')
    else:evaluate(a.run,a.arm,a.seed,a.stage=='smoke_eval')
