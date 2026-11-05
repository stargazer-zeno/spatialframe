"""Train and verify a small action policy against counterfactual answer rewards.

Usage: python -m mirrorframe.utility_policy prepare|fit. Frozen real D/T records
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

ART=ROOT/'artifacts/utility_policy_v1'
SEED=20261108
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


def train(x,y,head,arm,steps=400):
    """Expected full-information reward vs sparse preference BCE, same Adam/init.

    This is exact expected utility optimization, not fresh on-policy rollouts.
    The separate GPU smoke samples and updates from actual generated answers.
    """
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    z=torch.tensor(np.clip((x[:,COLUMNS]-head['mean'])/head['std'],-8,8),dtype=torch.float64)
    target=torch.tensor(y,dtype=torch.float64);w=torch.nn.Parameter(torch.tensor(head['weight'],dtype=torch.float64));b=torch.nn.Parameter(torch.tensor(head['bias'],dtype=torch.float64))
    l0=(z@w+b).detach();p0=torch.sigmoid(l0);optimizer=torch.optim.Adam([w,b],lr=.01)
    logs=[];snapshots={0:dict(head)}
    for step in range(1,steps+1):
        optimizer.zero_grad(set_to_none=True);logits=z@w+b;p=torch.sigmoid(logits)
        divergence=(p*(F.logsigmoid(logits)-F.logsigmoid(l0))+(1-p)*(F.logsigmoid(-logits)-F.logsigmoid(-l0))).mean()
        if arm=='Utility':task=-(p*(target-COST)).mean()
        elif arm=='Supervised':task=(target.abs()*F.binary_cross_entropy_with_logits(logits,(target>0).double(),reduction='none')).mean()
        else:raise ValueError('arm')
        loss=task+KL*divergence;loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_([w,b],1.));optimizer.step()
        logs.append(dict(step=step,loss=float(loss.detach()),task=float(task.detach()),kl=float(divergence.detach()),gradient_norm=norm))
        if step in STEPS:snapshots[step]=dict(head,weight=w.detach().tolist(),bias=float(b.detach()))
    return snapshots,logs


def choose(rows):
    eligible=[r for r in rows if r['gain']>0 and r['pair_gain']>=0 and sum(g>=0 for g in r['fold_gains'])>=4]
    if not eligible:return 0
    return max(eligible,key=lambda r:(r['pair_gain'],r['gain'],-r['calls'],-r['step']))['step']


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('frozen')
    p,f,_=previous.protocol()
    prior=read_jsonl(parent.TEACHER/'selection.jsonl')+sum([read_jsonl(parent.ART/(n+'.jsonl')) for n in ('fit','validation','smoke')],[])+read_jsonl(previous.ART/'held.jsonl')
    excluded={r['source_group'] for r in prior}
    remaining=[r for r in read_jsonl(INPUTS/'inputs.jsonl') if r['split'] in ('old_train','new_train') and r['source_group'] not in excluded]
    groups=sorted({r['source_group'] for r in remaining});order=np.random.default_rng(SEED).permutation(len(groups))
    held=[dict(r,cohort='held') for i in order for r in sorted((r for r in remaining if r['source_group']==groups[i]),key=lambda r:r['frame'])]
    if len(held)!=72 or len(groups)!=36:raise ValueError('reserved pool changed')
    for key in ('source_group','image_sha256','pair_id'):
        if {r[key] for r in held}&{r[key] for r in prior}:raise ValueError('overlap')
    fit=read_jsonl(parent.ART/'fit.jsonl');smoke=fit[:32];cal=read_jsonl(parent.ART/'calibration.jsonl')
    ART.mkdir(exist_ok=True)
    for name,rows in [('held',held),('calibration',cal),('live',held[:16]),('smoke',smoke)]:write_jsonl(ART/(name+'.jsonl'),rows)
    provider=Replay(p);bindings=[]
    for r in held+smoke:
        if sha256(r['image'])!=r['image_sha256']:raise ValueError('input changed')
        bindings.append(dict(question_id=r['question_id'],tool=provider(r['image'],r['question'])))
    write_jsonl(ART/'bindings.jsonl',bindings)
    write_json(ART/'protocol.json',dict(version='utility_policy_v1',seed=SEED,files={n:sha256(ART/n) for n in ('held.jsonl','calibration.jsonl','live.jsonl','smoke.jsonl','bindings.jsonl')},
        sources={n:sha256(ROOT/'src/mirrorframe'/n) for n in ('utility_policy.py','utility_policy_run.py')},parent_protocol_sha256=sha256(previous.ART/'protocol.json'),
        fit_raw_sha256=sha256(previous.COLLECT/'raw.jsonl'),folds_sha256=sha256(previous.ART/'folds.jsonl'),columns=COLUMNS,cost=COST,kl=KL,
        optimizer=dict(name='Adam',lr=.01,betas=[.9,.999],eps=1e-8,clip_norm=1.,steps=list(STEPS),precision='float64'),
        init='7 feature ridge penalty .2 trained on training fold only; logits=utility/.1; final full-fit init must reproduce prior Router',
        arms='Utility: maximize mean p*(Tcorrect-Dcorrect-.005) minus .01 Bernoulli KL to initialization. Supervised: abs(gain)*BCE(sign(gain)) averaged over same full batch plus same KL. Ties have zero preference loss. Both same parameters/init/Adam/400 max updates; equal updates not equal compute.',
        selection='fixed prior 5 source folds, independently choose each arm checkpoint0/25/100/400 by eligible question gain>0, pair gain>=0, >=4 nonnegative folds; lexicographic max pairgain, questiongain, fewer calls, earlier step; fallback0. Report all.',
        smoke='first32 fit questions, each2 independent Bernoulli actions using seed20261108, actual frozen VLM answer generation; selected cached exact V3 tool, no gold input. Reward correct-.005call. One SGD .05 leave-one-out REINFORCE update from selected Utility head; save and separate-process reload. Smoke head never used for reported evaluation.',
        evaluation='held72 + calibration106 seven actual modes D/T/O/INIT/UTILITY/SUPERVISED/UTILITY_O. live first16held D/UTILITY actual backend. No answer composition.',
        gate='On both held/calibration: Utility correct>D, pairs>=D; Utility correct>=Supervised and pairs>=Supervised, with strictly greater correct OR fewer calls; Utility correct>=Init and pairs>=Init. On held Utility correct>=Utility_O; 0<calls<all both. >=1 actual available online call and exact live choice/status/answer reproduction. Actual sampling/logprob/reward, nonzero SGD and exact separate reload must pass. No requirement of statistical significance for exploratory RL entry; no independent final claims.',
        exposure='remaining36 train sources are historically base-trained and right-body-heavy; no lower-left source remains. Old calibration exposed, no selection. Initial architecture chosen in earlier CV; current CV is development evidence, not nested final estimate.',
        evidence_verified=False,resume_supported=False))
    return dict(protocol_sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f,_=previous.protocol();c=json.loads((ART/'protocol.json').read_text())
    if sha256(previous.ART/'protocol.json')!=c['parent_protocol_sha256']:raise ValueError('parent changed')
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
    folds=np.array([r['fold'] for r in read_jsonl(previous.ART/'folds.jsonl')]);oof={(a,s):np.zeros(len(x)) for a in ('Utility','Supervised') for s in STEPS}
    cvlogs=[]
    for fold in range(5):
        init=initial(x[folds!=fold],y[folds!=fold])
        for arm in ('Utility','Supervised'):
            snapshots,logs=train(x[folds!=fold],y[folds!=fold],init,arm)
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
        snapshots,logs=train(x,y,init,arm);write_jsonl(dest/(arm+'_steps.jsonl'),logs)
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
