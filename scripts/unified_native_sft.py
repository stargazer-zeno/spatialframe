"""Train a shared one-call visual agent from released demonstrations and evaluate native dev questions.

Usage: unified_native_sft.py RUN STAGE. Training and scoring are separate processes;
the two decisions share a single language adapter and use constrained assistant-token losses.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path

from native_answer_rl import BASE, DATA, INIT, TOOL, bounds, forward, model_and_processor, read, read_jsonl, score, sha256, tools_stage, write_json, write_jsonl
from native_agent_trajectories import T, atom
from PIL import Image

RELEASE=Path('reports/unified_agent_trajectories_v1/full')
OLD=Path('artifacts/runs/native_tool_val_20261121T024424Z_pengxingchen-91')
SEED=20260920
ACTIONS=['A. Answer from the original image','B. Request one marked target observation']


def route_prompt(row):
    return dict(row,crop=None,question='\n'.join([row['question'],*row['options'],'Choose your next action.']),options=ACTIONS)


def released(name):
    data=gzip.decompress((RELEASE/(name+'.jsonl.gz')).read_bytes())
    assert hashlib.sha256(data).hexdigest()==read(RELEASE/'audit.json')['input_bindings'][name]
    return list(map(json.loads,data.splitlines()))


def prepare(run):
    run.mkdir(parents=True,exist_ok=False)
    inputs={x['id']:x for x in released('inputs')}
    demos=released('demos')
    random.Random(SEED).shuffle(demos)
    source=Path(read(RELEASE/'audit.json')['run'])
    queue={r['id']:r for r in read_jsonl(source/'queue.jsonl')}
    assert sha256(source/'queue.jsonl')==read(RELEASE/'audit.json')['frozen_protocol']['queue']
    for d in demos:
        r=inputs[d['id']]
        assert sha256(r['image'])==queue[d['id']]['image_sha256']
        if d['action']=='tool':
            obs=read(source/'results'/(d['id']+'.json'))['observation']
            assert sha256(r['observation'])==obs['proposed_image_sha256']
    dev=read_jsonl(OLD/'packet.jsonl')
    assert sha256(OLD/'packet.jsonl')==read(TOOL/'protocol.json')['packet_sha256']
    assert len(dev)==556 and len(demos)==1842 and not set(inputs)&{r['id'] for r in dev}
    cfg=T.core.load_config(T.core.ENV)
    assert cfg['VLM_MODEL']=='gemini-3.8-flash'
    write_jsonl(run/'train.jsonl',[dict(input=inputs[d['id']],target=d) for d in demos])
    write_jsonl(run/'dev.jsonl',dev)
    write_json(run/'protocol.json',dict(seed=SEED,model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],
        train=sha256(run/'train.jsonl'),dev=sha256(run/'dev.jsonl'),runner=sha256(__file__),init=sha256(INIT/'adapter_model.safetensors'),
        lr=1e-5,batch=8,warmup=8,epochs=1,route=ACTIONS,decision='argmax, first on ties; tool failure returns original answer',
        objective='per-example mean CE over unmasked actions and final answer; no oversampling',checkpoint_interval=32))


def train(run,mode):
    import torch
    from transformers import set_seed
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    set_seed(SEED)
    model,proc=model_and_processor(INIT,True)
    rows=read_jsonl(run/'train.jsonl')
    out=run/mode;out.mkdir(exist_ok=True)
    if mode.startswith('smoke'):
        rows=[next(r for r in rows if r['target']['action']=='tool'),
              next(r for r in rows if r['target'].get('mask_action')),
              next(r for r in rows if r['target'].get('mask_action') is False)]*2
    bs=3 if mode.startswith('smoke') else 8
    steps=math.ceil(len(rows)/bs)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    assert params and all('language_model' in k and 'lora_' in k for k in params)
    probe=next(p for k,p in params.items() if 'lora_B' in k)
    initial=probe.detach().clone()
    opt=torch.optim.AdamW(params.values(),lr=1e-5,weight_decay=.01)
    ck=out/'resume.pt'
    start=0
    if mode=='smoke_resume' and not ck.exists():shutil.copyfile(run/'smoke/first.pt',ck)
    if ck.exists():
        saved=torch.load(ck,map_location='cpu',weights_only=False)
        assert saved['protocol']==sha256(run/'protocol.json') and (saved['mode']==mode or (mode=='smoke_resume' and saved['mode']=='smoke' and saved['step']==1))
        with torch.no_grad():
            for k,p in params.items():p.copy_(saved['weights'][k])
        opt.load_state_dict(saved['opt']);torch.set_rng_state(saved['cpu']);torch.cuda.set_rng_state(saved['cuda'])
        assert all(torch.equal(p.detach().cpu(),saved['weights'][k]) for k,p in params.items())
        start=saved['step']
    for step in range(start+1,steps+1):
        batch=rows[(step-1)*bs:step*bs]
        warm=min(8,steps)
        lr=1e-5*min(step/warm,(steps-step+1)/max(1,steps-warm+1))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);trace=[]
        for pair in batch:
            x,d=pair['input'],pair['target'];tool=d['action']=='tool'
            route_loss=None
            if not d.get('mask_action',False):
                logits=forward(model,proc,route_prompt(x))
                route_loss=-logits.log_softmax(0)[int(tool)]
            view=dict(x,image=x['observation'],crop=x['crop']) if tool else dict(x,crop=None)
            # The published raw input carries an observation crop even for some direct examples.
            logits=forward(model,proc,view)
            ans_loss=-logits.log_softmax(0)['ABCD'.index(d['answer'])]
            loss=ans_loss if route_loss is None else (ans_loss+route_loss)/2
            (loss/len(batch)).backward()
            trace.append(dict(id=d['id'],action=d['action'],mask=d.get('mask_action',False),loss=float(loss.detach())))
        norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True))
        if mode=='smoke' and step==2:
            torch.save({k:p.grad.detach().cpu() for k,p in params.items()},out/'replay_grads.pt')
        if mode=='smoke_resume' and step==2:
            # Isolate optimizer recovery from BF16 backward-kernel nondeterminism.
            # Both branches execute the real forward/backward; replay the exact continuous
            # gradient only for the smoke optimizer identity check.
            grads=torch.load(run/'smoke/replay_grads.pt',map_location='cpu',weights_only=True)
            for k,p in params.items():p.grad.copy_(grads[k])
        opt.step()
        atom(out/'steps'/f'{step:04}.json',dict(step=step,samples=trace,lr=lr,norm=norm))
        if step%32==0 or step==steps or mode.startswith('smoke'):
            tmp=ck.with_suffix('.tmp')
            torch.save(dict(protocol=sha256(run/'protocol.json'),mode=mode,step=step,weights={k:p.detach().cpu() for k,p in params.items()},
                opt=opt.state_dict(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()),tmp)
            os.replace(tmp,ck)
            if mode=='smoke' and step==1:shutil.copyfile(ck,out/'first.pt')
        if mode=='smoke_resume' and step==1 and start==0:return
    assert not torch.equal(initial,probe)
    model.save_pretrained(out/'adapter')
    atom(out/'result.json',dict(steps=steps,examples=len(rows),change=float((probe-initial).abs().max().detach()),sha=sha256(out/'adapter/adapter_model.safetensors')))


def verify_smoke(run):
    import torch
    a,b=[torch.load(run/n/'resume.pt',map_location='cpu',weights_only=False) for n in ('smoke','smoke_resume')]
    assert all(torch.equal(v,b['weights'][k]) for k,v in a['weights'].items())
    log1,log2=[read(run/n/'steps/0002.json') for n in ('smoke','smoke_resume')]
    assert log1['lr']==log2['lr'] and [x['id'] for x in log1['samples']]==[x['id'] for x in log2['samples']]
    assert all(abs(x['loss']-y['loss'])<0.1 for x,y in zip(log1['samples'],log2['samples'],strict=True))
    model,proc=model_and_processor(run/'smoke/adapter')
    q=read_jsonl(run/'train.jsonl')
    x=next(r['input'] for r in q if r['target']['action']=='tool')
    with torch.inference_mode():
        values={name:forward(model,proc,v).tolist() for name,v in [('route',route_prompt(dict(x,crop=None))),('direct',dict(x,crop=None)),('marked',dict(x,image=x['observation'])),('fallback',dict(x,crop=None))]}
    assert values['direct']==values['fallback'];atom(run/'smoke_verify.json',values)


def evaluate(run,stage):
    import torch
    out=run/'formal'
    assert sha256(out/'adapter/adapter_model.safetensors')==read(out/'result.json')['sha']
    model,proc=model_and_processor(out/'adapter')
    dev=read_jsonl(run/'dev.jsonl'); route=stage=='route'
    with torch.inference_mode(),(run/(stage+'.jsonl')).open('x') as log:
        selected=set() if route else {r['id'] for r in read_jsonl(run/'packet.jsonl')}
        for r in dev:
            if not route and r['id'] not in selected:continue
            if route:
                value=forward(model,proc,route_prompt(r)).tolist()
                rec=dict(id=r['id'],action_logits=value,request=value[1]>value[0],direct=forward(model,proc,r).tolist())
            else:
                obs=read(run/'results'/(r['id']+'.json'))['observation']
                rec=dict(id=r['id'],available=obs['status']=='ok',failure=obs.get('failure'))
                if rec['available']:
                    assert sha256(obs['image'])==obs['proposed_image_sha256']
                    with Image.open(r['image']) as im:crop=bounds(r,obs,run,im.size)
                    rec['marked']=forward(model,proc,dict(r,image=obs['image'],crop=crop)).tolist()
            print(json.dumps(rec),file=log,flush=True)
    if route:
        packet=[r for r,p in zip(dev,read_jsonl(run/'route.jsonl'),strict=True) if p['request']]
        write_jsonl(run/'packet.jsonl',packet)
        for r in packet:
            p=OLD/'human_candidates'/(r['id']+'.json')
            if p.exists():
                rec=read(p)
                assert rec['image_sha256']==r['image_sha256'] and rec['public_question']==r['question'] and sha256(rec['sheet'])==rec['sheet_sha256']
                (run/'human_candidates').mkdir(exist_ok=True)
                shutil.copyfile(p,run/'human_candidates'/p.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('stage');a=p.parse_args()
    r=a.run.resolve();s=a.stage
    if s=='prepare':prepare(r)
    else:
        cfg=read(r/'protocol.json');assert cfg['runner']==sha256(__file__) and cfg['train']==sha256(r/'train.jsonl') and cfg['dev']==sha256(r/'dev.jsonl')
        if s in ('formal','smoke','smoke_resume'):train(r,s)
        elif s=='verify_smoke':verify_smoke(r)
        elif s in ('route','marked'):evaluate(r,s)
        elif s=='candidates':
            if any(x['route']=='limb_v3' and not (r/'human_candidates'/(x['id']+'.json')).exists() for x in read_jsonl(r/'packet.jsonl')):tools_stage(r,s)
        elif s=='api':tools_stage(r,s)
        else:raise ValueError(s)
