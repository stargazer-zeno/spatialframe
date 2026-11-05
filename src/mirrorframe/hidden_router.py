"""Test public hidden-state residual utility with source-isolated kernel ridge.

Usage: python -m mirrorframe.hidden_router prepare|fit. Existing immutable
hidden vectors and real D/T answers are reused; no model extraction or held
answers are loaded. Outputs frozen selection, compact heads and CV evidence.
"""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from . import conservative_router as base
from . import decoupled_router as parent
from . import paired_policy as prior
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT

ART=ROOT/'artifacts/hidden_router_v1'
SEED=20261110
COLUMNS=list(range(32,39))


def unit_hidden(hidden):
    h=np.asarray(hidden,dtype=np.float64)
    if h.shape[-1]!=2560 or not np.isfinite(h).all():raise ValueError('invalid hidden')
    return h/np.maximum(np.linalg.norm(h,axis=-1,keepdims=True),1e-12)


def base_scores(head,x):
    x=np.asarray(x,dtype=np.float64)
    return np.clip((x[...,COLUMNS]-head['mean'])/head['std'],-8,8)@head['weight']+head['bias']


def residual_fit(representation,target,penalty):
    """Dual ridge: mean residual square + penalty*||w||^2; train-only scale."""
    r=np.asarray(representation,dtype=np.float64);mean=r.mean(0)
    scale=max(float(np.sqrt(np.mean(np.sum((r-mean)**2,axis=1)))),1e-12)
    z=(r-mean)/scale;center=float(np.mean(target));gram=z@z.T
    alpha=np.linalg.solve(gram+len(z)*penalty*np.eye(len(z)),np.asarray(target)-center)
    weight=z.T@alpha
    return dict(mean=mean.tolist(),scale=scale,weight=weight.tolist(),bias=center,penalty=penalty)


def residual_scores(head,representation):
    return ((np.asarray(representation)-head['mean'])/head['scale'])@head['weight']+head['bias']


def predict(head,features,hidden):
    features=np.asarray(features,dtype=np.float64)
    if features.shape!=(39,) or not np.isfinite(features).all():raise ValueError('invalid public features')
    value=float(base_scores(head['base'],features))
    if head['representation']!='none':
        r=unit_hidden(hidden) if head['representation']=='full' else np.asarray(features)[:32]
        value+=float(residual_scores(head['residual'],r))
    margin=value-head['threshold']
    return dict(score=value,probability=float(1/(1+np.exp(-np.clip(margin/.1,-60,60)))),call=margin>0.)


def summary(scores,threshold,direct,tool,folds):
    calls=np.asarray(scores)>threshold;correct=direct+calls*(tool-direct)
    return dict(correct=int(correct.sum()),pairs=int(correct.reshape(-1,2).prod(1).sum()),calls=int(calls.sum()),
        fold_gains=[int((correct-direct)[folds==fold].sum()) for fold in range(5)])


def choose(candidates,anchor):
    eligible=[r for r in candidates if r['correct']>=anchor['correct'] and r['pairs']>=anchor['pairs']
        and (r['correct']>anchor['correct'] or r['pairs']>anchor['pairs'] or r['calls']<anchor['calls'])
        and sum(g>=0 for g in r['fold_gains'])>=4]
    if not eligible:return None
    return max(eligible,key=lambda r:(r['pairs'],r['correct'],-r['calls'],r['penalty'],int(r['representation']=='projection')))


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('frozen')
    p,f,_=prior.protocol();ART.mkdir(exist_ok=True)
    for name in ('held.jsonl','calibration.jsonl','live.jsonl','smoke.jsonl','bindings.jsonl'):write_jsonl(ART/name,read_jsonl(prior.ART/name))
    by={(r['question_id'],r['mode']):r for r in read_jsonl(base.COLLECT/'raw.jsonl')};items=read_jsonl(parent.ART/'fit.jsonl');manifest=[]
    for item in items:
        feature=by[item['question_id'],'D']['feature'];path=Path(feature['hidden_path'])
        if sha256(path)!=feature['hidden_sha256']:raise ValueError('hidden changed')
        h=np.load(path)
        if h.shape!=(2560,) or not np.isfinite(h).all():raise ValueError('invalid hidden')
        manifest.append(dict(question_id=item['question_id'],source_group=item['source_group'],path=str(path),sha256=feature['hidden_sha256']))
    write_jsonl(ART/'hidden_manifest.jsonl',manifest)
    write_json(ART/'protocol.json',dict(version='hidden_router_v1',seed=SEED,parent_protocol_sha256=sha256(prior.ART/'protocol.json'),
        files={n:sha256(ART/n) for n in ('held.jsonl','calibration.jsonl','live.jsonl','smoke.jsonl','bindings.jsonl','hidden_manifest.jsonl')},
        sources={n:sha256(ROOT/'src/mirrorframe'/n) for n in ('hidden_router.py','hidden_router_run.py')},
        fit_raw_sha256=sha256(base.COLLECT/'raw.jsonl'),folds_sha256=sha256(base.ART/'folds.jsonl'),
        representations=['full','projection'],penalties=[.001,.01,.1,1.],thresholds=[0.,.02],
        features='full: normalized public last hidden2560; projection: original frozen Gaussian projection32 of same normalized hidden; no gold/ID/paired-answer/tool-state features',
        objective='freeze train-fold confidence7 ridge .2 anchor; residual target=Tcorrect-Dcorrect-anchor_score. Center representation and divide by RMS centered vector norm within training fold only; mean residual square + lambda*weight L2; unpenalized residual intercept. Solve dual ridge, save equivalent primal head.',
        selection='same5 source folds; candidate must have correct and pairs >= strong greedy anchor, with more correct OR more pairs OR fewer calls, and >=4 nonnegative question-gain folds vs D. Rank pairs, correct, fewer calls, stronger regularization, projection tie-break. 16 candidates; else no_cv_advantage, skip all new GPU runs.',
        controls='Init confidence7 strong anchor; Matched alternative representation same lambda/threshold/true residual targets; Shuffle same chosen representation/lambda/threshold but complete-pair-shuffled residual targets, shared true anchor; no separate tuning.',
        gate='held/calibration Router correct>D, pairs>=D; Router correct/pairs >= Init/Matched/Shuffle, and for each control strictly more correct OR fewer calls. held Router correct>=Router_O; partial calls; >=1 real available online call with exact branch/answer/status reproduction. New-head sampling/reward/nonzero update/separate reload required. Do not claim speed from calls alone.',
        runtime='if CV improves anchor: first32fit each2 actual sampled answers; residual-head-only SGD .005 clip1 using reward correct-.005call and leave-one-out baseline; smoke head not evaluated. held72+calibration106 eight actual modes D/T/O/INIT/ROUTER/MATCHED/SHUFFLE/ROUTER_O; live16 D/ROUTER actual backend.',
        exposure='fit CV repeatedly used for development; held36 prior training exposure and body-right-heavy; calibration already exposed. No independent final claims.',
        evidence_verified=False,resume_supported=False))
    return dict(protocol_sha256=sha256(ART/'protocol.json'))


def protocol():
    p,f,_=prior.protocol();c=json.loads((ART/'protocol.json').read_text())
    if sha256(prior.ART/'protocol.json')!=c['parent_protocol_sha256']:raise ValueError('parent changed')
    for n,h in c['files'].items():
        if sha256(ART/n)!=h:raise ValueError('file changed '+n)
    for n,h in c['sources'].items():
        if sha256(ROOT/'src/mirrorframe'/n)!=h:raise ValueError('source changed '+n)
    return p,f,c


def load_fit(p,c):
    if sha256(base.COLLECT/'raw.jsonl')!=c['fit_raw_sha256'] or sha256(base.ART/'folds.jsonl')!=c['folds_sha256']:raise ValueError('fit changed')
    by={(r['question_id'],r['mode']):r for r in read_jsonl(base.COLLECT/'raw.jsonl')};items=read_jsonl(parent.ART/'fit.jsonl');labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    x=np.array([by[r['question_id'],'D']['feature']['features'] for r in items]);hidden=[];manifest=read_jsonl(ART/'hidden_manifest.jsonl')
    for item,record in zip(items,manifest):
        if item['question_id']!=record['question_id'] or sha256(record['path'])!=record['sha256']:raise ValueError('hidden binding changed')
        hidden.append(np.load(record['path']))
    d=np.array([by[r['question_id'],'D']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int)
    t=np.array([by[r['question_id'],'T']['semantic_answer']==labels[r['question_id']] for r in items],dtype=int)
    folds=np.array([r['fold'] for r in read_jsonl(base.ART/'folds.jsonl')])
    for i in range(0,len(items),2):
        if items[i]['source_group']!=items[i+1]['source_group'] or folds[i]!=folds[i+1]:raise ValueError('source split')
    h=unit_hidden(np.array(hidden));projection=np.load(parent.ART/'projection.npy')
    if np.max(np.abs(h@projection-x[:,:32]))>1e-12:raise ValueError('projection changed')
    return x,h,d,t,folds


def fit():
    p,f,c=protocol();tick=time.perf_counter()
    x,h,d,t,folds=load_fit(p,c);y=t-d;representations={'full':h,'projection':x[:,:32]};anchor_scores=np.zeros(len(x))
    oof={(rep,penalty):np.zeros(len(x)) for rep in c['representations'] for penalty in c['penalties']}
    for fold in range(5):
        train_mask=folds!=fold;anchor=base.ridge(x[train_mask],y[train_mask],COLUMNS,.2)
        anchor_scores[~train_mask]=base_scores(anchor,x[~train_mask]);target=y[train_mask]-base_scores(anchor,x[train_mask])
        for rep in c['representations']:
            for penalty in c['penalties']:
                residual=residual_fit(representations[rep][train_mask],target,penalty)
                oof[rep,penalty][~train_mask]=anchor_scores[~train_mask]+residual_scores(residual,representations[rep][~train_mask])
    anchor_result=summary(anchor_scores,0.,d,t,folds);candidates=[]
    for rep in c['representations']:
        for penalty in c['penalties']:
            for threshold in c['thresholds']:
                candidates.append(dict(representation=rep,penalty=penalty,threshold=threshold,**summary(oof[rep,penalty],threshold,d,t,folds)))
    chosen=choose(candidates,anchor_result);dest=ART/'heads';dest.mkdir(exist_ok=False)
    anchor=base.ridge(x,y,COLUMNS,.2);common=dict(version='hidden_residual_v1',base=anchor,representation='none',threshold=0.,protocol_sha256=sha256(ART/'protocol.json'),evidence_verified=False)
    write_json(dest/'Init.json',common);summaries={};indices=np.array([[2*i,2*i+1] for i in np.random.default_rng(SEED).permutation(len(x)//2)]).ravel()
    for arm in ('Router','Matched','Shuffle'):
        head=dict(common,arm=arm)
        if chosen:
            rep=chosen['representation'] if arm!='Matched' else ('projection' if chosen['representation']=='full' else 'full')
            target=y-base_scores(anchor,x)
            if arm=='Shuffle':target=target[indices]
            residual=residual_fit(representations[rep],target,chosen['penalty'])
            head.update(representation=rep,residual=residual,threshold=chosen['threshold'])
        write_json(dest/(arm+'.json'),head);loaded=json.loads((dest/(arm+'.json')).read_text())
        if [predict(head,v,w) for v,w in zip(x,h)]!=[predict(loaded,v,w) for v,w in zip(x,h)]:raise ValueError('reload mismatch')
        summaries[arm]=dict(head_sha256=sha256(dest/(arm+'.json')),residual_parameter_l1=float(np.abs(head['residual']['weight']).sum()+abs(head['residual']['bias'])) if chosen else 0.)
    write_jsonl(ART/'oof.jsonl',[dict(representation=rep,penalty=penalty,scores=values.tolist()) for (rep,penalty),values in oof.items()]);write_json(ART/'anchor_oof.json',anchor_scores.tolist())
    result=dict(status='complete',host=os.uname().nodename,pid=os.getpid(),selected=chosen,cv_added_information=chosen is not None,anchor=anchor_result,candidates=candidates,heads=summaries,
        head_sha256={a:sha256(dest/(a+'.json')) for a in ('Init','Router','Matched','Shuffle')},shuffle_indices=indices.tolist(),seconds=time.perf_counter()-tick,
        saved_reload_exact=True,protocol_sha256=sha256(ART/'protocol.json'),evidence_verified=False)
    write_json(ART/'training.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','fit']);args=parser.parse_args()
    print(json.dumps(prepare() if args.action=='prepare' else fit(),ensure_ascii=False))
