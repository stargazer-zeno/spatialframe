"""Train pair-reward policies while keeping each question input independent.

Usage: python -m mirrorframe.paired_policy prepare|fit. Frozen real D/T records
supply fit rewards, source-fold selection excludes evaluation. Outputs versioned
Bernoulli heads, optimizer traces, OOF choices and a reserved-source protocol.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from . import conservative_router as previous
from . import decoupled_router as parent
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT,ART as INPUTS,Replay
from . import utility_policy as prior

ART=ROOT/'artifacts/paired_policy_v1'
SEED=20261109
COST=.005
KL=.01
STEPS=(0,25,100,400)
COLUMNS=list(range(32,39))


def predict(head,features):
    x=np.asarray(features,dtype=np.float64)
    if x.shape!=(39,) or not np.isfinite(x).all():raise ValueError('invalid feature')
    z=np.clip((x[COLUMNS]-head['mean'])/head['std'],-8,8)
    logit=float(z@head['weight']+head['bias']);p=float(1/(1+np.exp(-np.clip(logit,-60,60))))
    return dict(logit=logit,probability=p,call=logit>0.)


def initial(x,y):
    h=previous.ridge(x,y,COLUMNS,.2)
    return dict(version='binary_utility_v1',mean=h['mean'],std=h['std'],weight=(np.asarray(h['weight'])/.1).tolist(),bias=h['bias']/.1)


def pair_objective(prob,direct,tool):
    """Expected joint reward; rows are adjacent body/screen training pairs."""
    expected=direct+prob*(tool-direct)
    paired=expected.reshape(-1,2)
    return (paired.prod(dim=1)+.25*paired.sum(dim=1)-COST*prob.reshape(-1,2).sum(dim=1)).mean()


def train(x,direct,tool,head,arm,steps=400):
    """Same-start paired expected reward vs fixed initial marginal preference."""
    import torch
    import torch.nn.functional as F
    if len(x)%2:raise ValueError('incomplete source pairs')
    torch.set_num_threads(4)
    z=torch.tensor(np.clip((x[:,COLUMNS]-head['mean'])/head['std'],-8,8),dtype=torch.float64)
    d=torch.tensor(direct,dtype=torch.float64);t=torch.tensor(tool,dtype=torch.float64);gain=t-d
    w=torch.nn.Parameter(torch.tensor(head['weight'],dtype=torch.float64));b=torch.nn.Parameter(torch.tensor(head['bias'],dtype=torch.float64))
    l0=(z@w+b).detach();p0=torch.sigmoid(l0);e0=d+p0*gain
    marginal=gain*(e0.reshape(-1,2).flip(1).reshape(-1)+.25)-COST
    optimizer=torch.optim.Adam([w,b],lr=.01);logs=[];snapshots={0:dict(head)}
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True);logits=z@w+b;p=torch.sigmoid(logits)
        divergence=(p*(F.logsigmoid(logits)-F.logsigmoid(l0))+(1-p)*(F.logsigmoid(-logits)-F.logsigmoid(-l0))).mean()
        if arm=='Utility':task=-pair_objective(p,d,t)
        elif arm=='Supervised':task=(marginal.abs()*F.binary_cross_entropy_with_logits(logits,(marginal>0).double(),reduction='none')).mean()
        else:raise ValueError('arm')
        loss=task+KL*divergence;loss.backward();norm=float(torch.nn.utils.clip_grad_norm_([w,b],1.));optimizer.step()
        logs.append(dict(step=step,loss=float(loss.detach()),task=float(task.detach()),kl=float(divergence.detach()),gradient_norm=norm))
        if step in STEPS:snapshots[step]=dict(head,weight=w.detach().tolist(),bias=float(b.detach()))
    return snapshots,logs


def choose(rows):
    eligible=[r for r in rows if r['gain']>0 and r['pair_gain']>=0 and sum(g>=0 for g in r['fold_gains'])>=4]
    if not eligible:return 0
    return max(eligible,key=lambda r:(r['pair_gain'],r['gain'],-r['calls'],-r['step']))['step']


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('frozen')
    p,f,old=prior.protocol();ART.mkdir(exist_ok=True)
    # Reuse the still-unrun reserved pool/order and smoke sources, without new sampling.
    for name in ('held.jsonl','calibration.jsonl','live.jsonl','smoke.jsonl','bindings.jsonl'):
        write_jsonl(ART/name,read_jsonl(prior.ART/name))
    write_json(ART/'protocol.json',dict(version='paired_policy_v1',seed=SEED,
        files={n:sha256(ART/n) for n in ('held.jsonl','calibration.jsonl','live.jsonl','smoke.jsonl','bindings.jsonl')},
        sources={n:sha256(ROOT/'src/mirrorframe'/n) for n in ('paired_policy.py','paired_policy_run.py')},
        parent_protocol_sha256=sha256(prior.ART/'protocol.json'),fit_raw_sha256=old['fit_raw_sha256'],folds_sha256=old['folds_sha256'],columns=COLUMNS,cost=COST,kl=KL,
        optimizer=old['optimizer'],init=old['init'],selection=old['selection'],gate=old['gate'],exposure=old['exposure'],
        arms='Utility: mean over sources E[c_body*c_screen + .25*(c_body+c_screen) - .005*(a_body+a_screen)], with independent per-question Bernoulli actions; subtract .01 mean per-action KL to init. Supervised: per-action weighted BCE target sign of frozen initial marginal gain (T-D)*(other_initial_expected_correct+.25)-.005; same initialization, optimizer, budget and KL. Labels/other question used only to compute offline training rewards, never policy inputs.',
        smoke='first16 fit sources, two independent joint trajectories each; body0/body1/screen0/screen1 generated independently. Source reward both_correct+.25*number_correct-.005*number_calls. Leave-one-trajectory-out baseline, sum two action log probabilities per trajectory; one SGD.05/clip1 update, save and separate-process reload. Smoke head not evaluated.',
        evaluation=old['evaluation'],skip='If Init/Utility/Supervised final parameters are identical, do not generate held/calibration/live outcomes; still check new paired sampling reward/update/reload. No change to failing gate.',
        inputs='Each model/head receives only current image/question features. Source pairing and gold only in post-generation training reward or offline scoring.',
        evidence_verified=False,resume_supported=False))
    return dict(protocol_sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f,_=prior.protocol();c=json.loads((ART/'protocol.json').read_text())
    if sha256(prior.ART/'protocol.json')!=c['parent_protocol_sha256']:raise ValueError('parent changed')
    for n,h in c['files'].items():
        if sha256(ART/n)!=h:raise ValueError('input changed '+n)
    for n,h in c['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/n)!=h:raise ValueError('source changed '+n)
    return p,f,c


def fit():
    p,f,c=protocol();tick=time.perf_counter()
    if sha256(previous.COLLECT/'raw.jsonl')!=c['fit_raw_sha256'] or sha256(previous.ART/'folds.jsonl')!=c['folds_sha256']:raise ValueError('fit changed')
    by={(r['question_id'],r['mode']):r for r in read_jsonl(previous.COLLECT/'raw.jsonl')};items=read_jsonl(parent.ART/'fit.jsonl');labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    x=np.array([by[r['question_id'],'D']['feature']['features'] for r in items]);d=np.array([by[r['question_id'],'D']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int)
    t=np.array([by[r['question_id'],'T']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int);y=t-d
    folds=np.array([r['fold'] for r in read_jsonl(previous.ART/'folds.jsonl')])
    for i in range(0,len(items),2):
        if items[i]['source_group']!=items[i+1]['source_group'] or folds[i]!=folds[i+1] or [r['frame'] for r in items[i:i+2]]!=['body','screen']:raise ValueError('source pair order')
    oof={(a,s):np.zeros(len(x)) for a in ('Utility','Supervised') for s in STEPS}
    cvlogs=[]
    for fold in range(5):
        init=initial(x[folds!=fold],y[folds!=fold])
        for arm in ('Utility','Supervised'):
            snapshots,logs=train(x[folds!=fold],d[folds!=fold],t[folds!=fold],init,arm)
            cvlogs.extend(dict(r,fold=fold,arm=arm) for r in logs)
            for step,h in snapshots.items():oof[arm,step][folds==fold]=[predict(h,v)['probability'] for v in x[folds==fold]]
    candidates={};selected={}
    for arm in ('Utility','Supervised'):
        candidates[arm]=[]
        for step in STEPS:
            calls=oof[arm,step]>.5;result=d+calls*y
            candidates[arm].append(dict(step=step,gain=int((result-d).sum()),pair_gain=int(np.prod(result.reshape(-1,2),axis=1).sum()-np.prod(d.reshape(-1,2),axis=1).sum()),calls=int(calls.sum()),fold_gains=[int((result-d)[folds==k].sum()) for k in range(5)]))
        selected[arm]=choose(candidates[arm])
    dest=ART/'heads';dest.mkdir(exist_ok=False);init=initial(x,y);write_json(dest/'Init.json',init)
    old=json.loads((previous.ART/'heads/Router.json').read_text())
    if max(abs(predict(init,v)['probability']-previous.predict(old,v)['probability']) for v in x)>1e-14:raise ValueError('initial policy changed')
    records={}
    for arm in ('Utility','Supervised'):
        snapshots,logs=train(x,d,t,init,arm);write_jsonl(dest/(arm+'_steps.jsonl'),logs)
        for step,checkpoint in snapshots.items():write_json(dest/(arm+'_step'+str(step)+'.json'),checkpoint)
        h=dict(snapshots[selected[arm]],arm=arm,selected_step=selected[arm],protocol_sha256=sha256(ART/'protocol.json'),evidence_verified=False)
        write_json(dest/(arm+'.json'),h)
        if [predict(h,v) for v in x]!=[predict(json.loads((dest/(arm+'.json')).read_text()),v) for v in x]:raise ValueError('save/reload mismatch')
        records[arm]=dict(selected_step=selected[arm],nonzero_steps=sum(r['gradient_norm']>0 for r in logs),parameter_l1_delta=float(np.abs(np.r_[h['weight'],h['bias']]-np.r_[init['weight'],init['bias']]).sum()),selected_head_sha256=sha256(dest/(arm+'.json')))
    write_jsonl(ART/'cv_steps.jsonl',cvlogs);write_jsonl(ART/'oof.jsonl',[dict(arm=a,step=s,probabilities=v.tolist()) for (a,s),v in oof.items()])
    result=dict(status='complete',selected=selected,candidates=candidates,training=records,head_sha256={a:sha256(dest/(a+'.json')) for a in ('Init','Utility','Supervised')},seconds=time.perf_counter()-tick,
        protocol_sha256=sha256(ART/'protocol.json'),saved_reload_exact=True,evidence_verified=False)
    write_json(ART/'training.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','fit']);args=parser.parse_args()
    print(json.dumps(prepare() if args.action=='prepare' else fit(),ensure_ascii=False))
