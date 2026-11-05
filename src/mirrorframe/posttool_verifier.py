"""Fit a same-question answer verifier after tool observations are available.

Usage: python -m mirrorframe.posttool_verifier prepare|fit [--run COLLECT_RUN].
Only existing fit D/T/O answers and newly collected public confidence enter
source-fold model selection. Reserved-source evaluation is a later frozen stage.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from . import hidden_router as prior
from . import conservative_router as anchor
from . import decoupled_router as parent
from .io import read_jsonl,write_json,write_jsonl,sha256
from .pipeline_resources import ROOT

ART=ROOT/'artifacts/posttool_verifier_v1'
SEED=20261111
COLLECT=anchor.COLLECT
SMOKE=COLLECT.parent/'smoke'
SIDES=('left','right','unknown')


def confidence(logits,normalizer,answer):
    logits=np.asarray(logits,dtype=np.float64)
    if logits.shape!=(3,) or not np.isfinite(logits).all() or not np.isfinite(normalizer):raise ValueError('invalid logits')
    p=np.exp(logits-logits.max());p/=p.sum()
    chosen=float(p[SIDES.index(answer)]) if answer in SIDES else 0.
    bounded=np.clip(chosen,1e-6,1-1e-6)
    return dict(chosen=chosen,log_odds=float(np.log(bounded/(1-bounded))),mass=float(np.exp(logits-normalizer).sum()))


def features(d,t,status,question):
    """No gold, IDs or cross-question answers: only observed same-question state."""
    a=confidence(d['side_logits'],d['log_normalizer'],d['semantic_answer'])
    b=confidence(t['side_logits'],t['log_normalizer'],t['semantic_answer'])
    return [b['log_odds']-a['log_odds'],float(np.log(max(b['mass'],1e-30)/max(a['mass'],1e-30))),float(status=='ok'),float('其自身' in question or '身体' in question)]


def fit_head(x,y,disagree,columns,penalty):
    values=np.asarray(x,dtype=float)[disagree][:,columns];targets=np.asarray(y,dtype=float)[disagree]
    if len(values)==0:return dict(columns=columns,mean=[0.]*len(columns),std=[1.]*len(columns),weight=[0.]*len(columns),bias=0.,penalty=penalty,fit_disagreements=0)
    mean=values.mean(0);std=np.maximum(values.std(0),1e-6);z=np.clip((values-mean)/std,-8,8);a=np.c_[z,np.ones(len(z))]
    reg=np.diag([penalty]*len(columns)+[0.]);w=np.linalg.solve(a.T@a/len(a)+reg,a.T@targets/len(a))
    return dict(columns=columns,mean=mean.tolist(),std=std.tolist(),weight=w[:-1].tolist(),bias=float(w[-1]),penalty=penalty,fit_disagreements=len(values))


def predict(head,x,direct_answer,second_answer):
    x=np.asarray(x,dtype=float)
    if x.shape!=(4,) or not np.isfinite(x).all():raise ValueError('invalid verifier features')
    if direct_answer==second_answer:return dict(score=0.,probability_second=0.,selected='D',semantic_answer=direct_answer)
    z=np.clip((x[head['columns']]-head['mean'])/head['std'],-8,8);score=float(z@head['weight']+head['bias']);second=score>0.
    return dict(score=score,probability_second=float(1/(1+np.exp(-np.clip(score/.1,-60,60)))),selected='S' if second else 'D',semantic_answer=second_answer if second else direct_answer)


def shuffle_targets(y,disagree,seed):
    """Shuffle complete source pairs within their public disagreement patterns."""
    if len(y)%2:raise ValueError('unpaired')
    rng=np.random.default_rng(seed);indices=np.arange(len(y));pairs=np.asarray(disagree).reshape(-1,2)
    for pattern in ((False,False),(False,True),(True,False),(True,True)):
        groups=np.flatnonzero(np.all(pairs==pattern,axis=1));permutation=rng.permutation(groups)
        for dst,src in zip(groups,permutation):indices[2*dst:2*dst+2]=[2*src,2*src+1]
    return np.asarray(y)[indices],indices


def prepare():
    if (ART/'protocol.json').exists():raise FileExistsError('already frozen')
    p,f,old=prior.protocol();ART.mkdir(exist_ok=True)
    for name,source in [('fit',parent.ART/'fit.jsonl'),('smoke',parent.ART/'smoke.jsonl')]:write_jsonl(ART/(name+'.jsonl'),read_jsonl(source))
    sources={}
    for name,run in [('fit',COLLECT),('smoke',SMOKE)]:
        status=json.loads((run/'status.json').read_text());raw_sha=sha256(run/'raw.jsonl')
        if status['status']!='complete' or status['raw_sha256']!=raw_sha:raise ValueError('teacher changed')
        if name=='fit' and raw_sha!=old['fit_raw_sha256']:raise ValueError('parent teacher mismatch')
        sources[name]=dict(run=str(run),raw_sha256=raw_sha,config_sha256=sha256(run/'config.json'))
    write_json(ART/'protocol.json',dict(version='posttool_verifier_v1',seed=SEED,parent_protocol_sha256=sha256(prior.ART/'protocol.json'),
        files={n:sha256(ART/n) for n in ('fit.jsonl','smoke.jsonl')},teachers=sources,folds_sha256=sha256(anchor.ART/'folds.jsonl'),
        sources={n:sha256(ROOT/'src/mirrorframe'/n) for n in ('posttool_verifier.py','posttool_collect.py')},
        features='four post-observation features: chosen-answer conditional log-odds(second)-log-odds(D); log side-probability-mass ratio(second/D); actual observed tool ok; public body-question flag. Never gold, IDs, candidate left/right identity as a separate feature, or other-question answers.',
        candidates=dict(columns=[[0],[0,1,2,3]],penalties=[.2,2.],threshold=0.),
        optimization='ridge target=int(second correct)-int(D correct), fit only public semantic disagreement rows; same-answer rows deterministically retain D. Train-fold disagreement-only mean/std; clipped +/-8; no per-gold filtering. Full-batch closed form, same-source rows stay in fold.',
        controls='D, fixed T, fixed O, higher-chosen-confidence heuristic, existing strong pre-call anchor; O verifier same selected columns/penalty with D/O disagreement labels; Shuffle same T features/mask/normalization and targets shuffled by source pairs within public disagreement patterns.',
        cv_gate='Verifier question count strictly > max(D,T,strong pre-call anchor), pair count >= max(D,T,anchor,confidence heuristic), correct>=confidence heuristic; >=4 folds nonnegative question gains vs D. Rank pair count, question count, fewer selected second answers, fewer dimensions, stronger penalty. Else no_cv_advantage.',
        collection='smoke8 and fit512: actual T/O no-cache confidence forwards; reuse original D confidence and original true D/T/O candidate generations bound by raw/config/model hashes. Exact input tokens and rebuilt image pixels must match; global first-token argmax agreement is reported, not used to exclude or relabel. Confidence forwards are features, not claims of cache-mode sampling probabilities.',
        scope='This stage collects train-only observed-state evidence and freezes a candidate. No held/calibration/actual online evaluation or new RL. A selected verifier requires a separate frozen actual-episode validation with both candidates generated in episode, all compute costs, fixed D/T and matched O controls, plus actual selection sampling/update/reload before RL entry.',
        exposure='fit repeatedly used for development; preserved final36 train sources not opened; historical training exposure remains; no independent final claim',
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


def data(run,p,c):
    run=Path(run).resolve();status=json.loads((run/'status.json').read_text());config=json.loads((run/'config.json').read_text())
    if config['smoke'] or status['status']!='complete' or status['raw_sha256']!=sha256(run/'raw.jsonl'):raise ValueError('invalid fit collection')
    items=read_jsonl(ART/'fit.jsonl');rows=read_jsonl(run/'raw.jsonl');by={(r['question_id'],r['mode']):r for r in rows}
    if len(rows)!=1024 or len(by)!=1024:raise ValueError('incomplete/duplicate collection')
    labels={r['question_id']:r['semantic_answer'] for r in read_jsonl(p['labels'])}
    teacher={(r['question_id'],r['mode']):r for r in read_jsonl(COLLECT/'raw.jsonl')}
    if sha256(COLLECT/'raw.jsonl')!=c['teachers']['fit']['raw_sha256']:raise ValueError('teacher changed')
    values={};answers={};hits={};disagree={}
    d=[teacher[r['question_id'],'D']['semantic_answer'] for r in items]
    hits['D']=np.array([answer==labels[r['question_id']] for answer,r in zip(d,items)],dtype=int);answers['D']=d
    for mode in ('T','O'):
        values[mode]=np.array([by[r['question_id'],mode]['verifier_features'] for r in items]);answers[mode]=[by[r['question_id'],mode]['semantic_answer'] for r in items]
        hits[mode]=np.array([answer==labels[r['question_id']] for answer,r in zip(answers[mode],items)],dtype=int)
        disagree[mode]=np.array([a!=b for a,b in zip(d,answers[mode])])
    folds=np.array([r['fold'] for r in read_jsonl(anchor.ART/'folds.jsonl')])
    if sha256(anchor.ART/'folds.jsonl')!=c['folds_sha256']:raise ValueError('folds changed')
    return items,values,answers,hits,disagree,folds


def metrics(selected,d,s,folds):
    result=np.where(selected,s,d)
    return dict(correct=int(result.sum()),pairs=int(result.reshape(-1,2).prod(1).sum()),selected_second=int(np.sum(selected)),fold_gains=[int((result-d)[folds==k].sum()) for k in range(5)])


def fit(run):
    p,f,c=protocol();tick=time.perf_counter();items,x,answers,hits,mask,folds=data(run,p,c);d=hits['D'];t=hits['T'];y=t-d
    old={(r['question_id'],r['mode']):r for r in read_jsonl(COLLECT/'raw.jsonl')};old_x=np.array([old[r['question_id'],'D']['feature']['features'] for r in items]);init=np.zeros(512,dtype=bool)
    for fold in range(5):
        train=folds!=fold;h=anchor.ridge(old_x[train],y[train],list(range(32,39)),.2);h['threshold']=0.
        init[~train]=[anchor.predict(h,v)['call'] for v in old_x[~train]]
    controls=dict(D=metrics(np.zeros(512,dtype=bool),d,t,folds),T=metrics(np.ones(512,dtype=bool),d,t,folds),O=metrics(np.ones(512,dtype=bool),d,hits['O'],folds),Init=metrics(init,d,t,folds),Confidence=metrics(mask['T']&(x['T'][:,0]>0.),d,t,folds))
    candidates=[];oof=[]
    for columns in c['candidates']['columns']:
        for penalty in c['candidates']['penalties']:
            scores=np.zeros(512);fold_counts=[]
            for fold in range(5):
                train=folds!=fold;head=fit_head(x['T'][train],y[train],mask['T'][train],columns,penalty);fold_counts.append(head['fit_disagreements'])
                for i in np.flatnonzero(~train):scores[i]=predict(head,x['T'][i],answers['D'][i],answers['T'][i])['score']
            record=dict(candidate=len(candidates),columns=columns,penalty=penalty,**metrics(mask['T']&(scores>0.),d,t,folds))
            candidates.append(record);oof.append(dict(candidate=record['candidate'],scores=scores.tolist(),fold_training_disagreements=fold_counts))
    eligible=[r for r in candidates if r['correct']>max(controls[a]['correct'] for a in ('D','T','Init')) and r['correct']>=controls['Confidence']['correct']
        and r['pairs']>=max(controls[a]['pairs'] for a in ('D','T','Init','Confidence')) and sum(v>=0 for v in r['fold_gains'])>=4]
    chosen=max(eligible,key=lambda r:(r['pairs'],r['correct'],-r['selected_second'],-len(r['columns']),r['penalty'])) if eligible else None
    dest=ART/'heads';dest.mkdir(exist_ok=False);heads={};shuffled,indices=shuffle_targets(y,mask['T'],SEED)
    if chosen:
        for arm,mode,target in [('Verifier','T',y),('Unmarked','O',hits['O']-d),('Shuffle','T',shuffled)]:
            head=fit_head(x[mode],target,mask[mode],chosen['columns'],chosen['penalty']);head.update(arm=arm,version='posttool_verifier_v1',protocol_sha256=sha256(ART/'protocol.json'),evidence_verified=False)
            write_json(dest/(arm+'.json'),head);loaded=json.loads((dest/(arm+'.json')).read_text())
            if [predict(head,v,a,b) for v,a,b in zip(x[mode],answers['D'],answers[mode])]!=[predict(loaded,v,a,b) for v,a,b in zip(x[mode],answers['D'],answers[mode])]:raise ValueError('reload mismatch')
            heads[arm]=dict(sha256=sha256(dest/(arm+'.json')),disagreements=head['fit_disagreements'])
    write_jsonl(ART/'oof.jsonl',oof)
    result=dict(status='complete',selected=chosen,candidates=candidates,controls=controls,cv_added_information=chosen is not None,heads=heads,
        collect_run=str(Path(run).resolve()),collect_raw_sha256=sha256(Path(run)/'raw.jsonl'),shuffle_indices=indices.tolist(),teacher_reuse=True,new_answer_generations=0,
        fit_disagreements={m:int(mask[m].sum()) for m in ('T','O')},seconds=time.perf_counter()-tick,protocol_sha256=sha256(ART/'protocol.json'),evidence_verified=False)
    write_json(ART/'training.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','fit']);parser.add_argument('--run');args=parser.parse_args()
    if args.action=='fit' and not args.run:parser.error('--run required')
    print(json.dumps(prepare() if args.action=='prepare' else fit(args.run),ensure_ascii=False))
