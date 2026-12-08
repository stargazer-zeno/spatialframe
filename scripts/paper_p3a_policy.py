"""Train and freeze CPU two-action routing policies. Usage: RUN P2_RUN.

Train banks combine sealed cyclic Init with original/marked SFT scores. A local
contextual bandit optimizes observed advantage minus unit call cost. Only the
public question, displayed options and four original-view statistics enter it.
"""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from eval_native_gain_gate import labels
from native_chain_scores import SEEDS
from native_local_request_rl import encoder,lexical
from native_request_bandit import expit
from native_semantic_evidence import text_body
from paper_p1_ablate import aligned,gate
from paper_p1_direct import digest,save
from paper_p1_evidence import joint,read
from paper_p1_routes import limb_part

KS=(24,64,160)
BUDGETS=np.arange(0,101,5)/100
LAMBDAS=sorted(set(np.round(np.arange(-.25,.651,.005),3).tolist()+[-1.01,1.01]))
NAMES=('RL','CE','CE-budget','Entropy','Margin')


def matrix(questions,vocab):
    tokens={t:i for i,t in enumerate(vocab)}
    a=np.zeros((len(questions),len(vocab)+8))
    for vec,(q,opts,features) in zip(a,questions,strict=True):
        for t in lexical({'question':q}):
            if t in tokens:vec[tokens[t]]=vocab[t]
        word=vec[:len(tokens)]
        word/=max(1.,np.linalg.norm(word))
        part=limb_part(q,len(opts))
        vec[-8:]=[*np.multiply(features,[.7,.6,.4,.5]),float(len(opts)==4),float(bool(part)),
                  .65*float(part in ('hand','arm','wrist','elbow')), .5*float('paw' in q.lower())]
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)


def neighbors(train,query):
    vocab=encoder([{'question':r[0]} for r in train])
    sim=matrix(query,vocab)@matrix(train,vocab).T
    idx=np.argsort(-sim,axis=1,kind='stable')[:,:min(max(KS),len(train))]
    return idx,np.take_along_axis(sim,idx,axis=1)


def utilities(idx,similarity,gains,k):
    idx=idx[:,:k];sim=similarity[:,:k]
    weights=np.exp(12*(sim-sim[:,:1]))
    weights/=weights.sum(axis=1,keepdims=True)
    y=gains[idx]
    return np.stack([np.sum(weights*v,axis=1) for v in (y,y>0,y>=0)],axis=1)


def summarize_score(scores,actions,gold):
    return float(np.where(actions,scores[:,1],scores[:,0]).astype(int).__eq__(gold).mean())


def training(p2):
    seal=read(p2/'public_seal.json')
    items=joint.public_rows(joint.OLD,'train')
    ys=labels('train',{it['id']:len(it['options']) for it in items})
    y=np.array(['ABCD'.index(ys[it['id']]['answer']) for it in items])
    rows=[]
    for seed in SEEDS:
        path=p2/f'prior_{seed}.json'
        assert digest(path)==seal[path.name]
        scores=joint.score_rows(joint.OLD,'train',items,seed)
        features=[];actions=[];init=[]
        for it,p,vs in zip(items,read(path),scores,strict=True):
            assert it['id']==p['id']
            raw=gate.rotations([v['direct'] for v in vs])
            texts=[text_body(o) for o in it['options']]
            direct=gate.public_raw_choice(raw,texts)
            call=p['init'][0]
            assert p['routed'] or call==direct
            if not p['routed'] and it['observation']:
                call=gate.public_raw_choice(gate.rotations([v['marked'] for v in vs]),texts)
            features.append([it['question'],it['options'],raw.features])
            actions.append([direct,call]);init.append(p['init'][0])
        rows.append((features,np.array(actions),np.array(init)))
    return rows,y,[it['source_group'] for it in items]


def action(point,u,raw):
    arm=point['method'];t=point['threshold']
    if arm=='RL':return u[:,0]>t
    if arm=='CE':return (np.ones(len(u)) if t< -1 else np.zeros(len(u)) if t>=1 else u[:,2 if t<0 else 1])>.5
    if arm=='CE-budget':return u[:,1]>t
    if arm=='Entropy':return raw[:,1]>t
    if arm=='Margin':return -raw[:,0]>t
    raise ValueError(arm)


def points_for(u,raw):
    points={}
    for l in LAMBDAS:
        for arm in ('RL','CE'):
            points[f'{arm}:{l:.3f}']=dict(method=arm,threshold=l)
    for arm,score in [('Entropy',raw[:,1]),('Margin',-raw[:,0]),('CE-budget',u[:,1])]:
        for b in BUDGETS:
            t=np.quantile(score,1-b) if 0<b<1 else (2. if b==0 else -2.)
            points[f'{arm}:{b:.2f}']=dict(method=arm,threshold=float(t))
    return points


def train(run,p2):
    sets,y,groups=training(p2)
    folds=list(gate.group_folds(groups))
    assert len(set(groups))==2246 and len(y)==2247
    curves={};banks={};configs={}
    for seed,(rows,ac,init) in zip(SEEDS,sets,strict=True):
        gains=(ac[:,1]==y).astype(int)-(ac[:,0]==y)
        scores={k:np.zeros((len(y),3)) for k in KS}
        for tr,ho in folds:
            assert not set(np.array(groups)[tr])&set(np.array(groups)[ho])
            idx,sim=neighbors([rows[i] for i in tr],[rows[i] for i in ho])
            for k in KS:scores[k][ho]=utilities(idx,sim,gains[tr],k)
        def utility(k):
            return np.mean([np.mean((scores[k][:,0]>l)*(gains-l)) for l in (0,.01,.02,.05,.1,.15,.25,.4,.6)])
        k=max(KS,key=lambda k:(utility(k),k))
        u=scores[k];raw=np.array([r[2] for r in rows])
        pts=points_for(u,raw)
        configs[seed]=dict(k=k,cv_objectives={k:utility(k) for k in KS},points=pts)
        for name,pt in pts.items():
            a=action(pt,u,raw)
            deltas=(a*gains)
            curves.setdefault(name,[]).append(dict(rate=float(a.mean()),accuracy=float(((ac[:,0]==y)+deltas).mean()),
                 init=float((init==y).mean()),correct=int(np.where(a,ac[:,1],ac[:,0]).__eq__(y).sum()),n=len(y)))
        banks[seed]=dict(features=rows,gains=gains.tolist())
    mean=lambda n,f:float(np.mean([v[f] for v in curves[n]]))
    rl=[n for n in curves if n.startswith('RL:') and float(n[3:])>=0]
    high=max(rl,key=lambda n:(mean(n,'accuracy'),-mean(n,'rate')))
    ok=[n for n in rl if mean(n,'accuracy')>=mean(high,'init')-.01]
    balanced=min(ok,key=lambda n:(mean(n,'rate'),-mean(n,'accuracy'))) if ok else high
    picks={'Balanced-Pareto':balanced,'High-Accuracy':high}
    matched={}
    for label,name in picks.items():
        matched[label]={}
        for arm in ('Entropy','Margin','CE-budget'):
            candidates=[n for n in curves if n.startswith(arm+':')]
            matched[label][arm]={key:min(candidates,key=lambda n:(abs(mean(n,f)-mean(name,f)),mean(n,'rate')))
                                 for key,f in [('rate','rate'),('accuracy','accuracy')]}
    save(run/'bank.json',banks)
    save(run/'oof.json',curves)
    save(run/'protocol.json',dict(seeds=SEEDS,features='public train-fold IDF word/bigrams; raw margin/entropy/votes/JS; options count and lexical limb/paw',
        training='5 source-held folds; choose k by mean OOF net utility across nine nonnegative costs; cosine kernel exp(12 similarity)',
        objective='local exact expected Bernoulli reward p*(E[Call-Skip]-lambda); greedy optimum; no prior lock or KL. CE estimates Pr(gain-lambda>0).',
        partition_seed=20260920,bootstrap_draws=2000,random_repetitions=128,lambda_grid=LAMBDAS,
        coverage='negative lambda supplementary call subsidy; positive costs only eligible for named operating points',
        selection='highest OOF accuracy (ties fewer calls); balanced minimum calls within 1pp of Init, else high',
        call='old request: frozen Init; newly requested: P1 forced cyclic marked or original fallback',configs=configs,
        picks=picks,train_matched=matched,raw_bank_hash=digest(run/'bank.json'),oof_hash=digest(run/'oof.json'),
        train_prior_seal=digest(p2/'public_seal.json'),worker=digest(Path(__file__))))
    save(run/'protocol_seal.json',{'protocol.json':digest(run/'protocol.json')})
    print(picks,[(n,mean(v,'accuracy'),mean(v,'rate')) for n,v in picks.items()],flush=True)


if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]))
