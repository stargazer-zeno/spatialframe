"""Fit a local contextual-bandit request policy from real paired tool outcomes.

Use RUN_V1 NEW_RUN. Select neighborhood size and KL on source-excluded training
neighbors. Freeze fitted policies before scoring dev. Both RL and same-input
action supervision use the same feature space, candidates and cached readers.
"""
from collections import Counter
import hashlib
from pathlib import Path
import re
import sys

import numpy as np
from native_request_bandit import SEEDS, check, data, dispatch, expit, immutable, joint, load, sha, targets, _bootstrap

KS = (16,48,96)
BETAS = (.02,.08)
ARMS = ("RL","CE")


def lexical(item):
    words = re.findall(r"[a-z]+",item["question"].lower())
    return set(words + [a+" "+b for a,b in zip(words,words[1:])])


def encoder(train):
    freq=Counter(t for i in train for t in lexical(i))
    return {t:float(np.log((1+len(train))/(1+n))+1.) for t,n in sorted(freq.items()) if n>=3}


def encode(items, states, vocab):
    index={t:j for j,t in enumerate(vocab)}
    x=np.zeros((len(items),len(vocab)+8))
    for vec,item,state in zip(x,items,states,strict=True):
        for token in lexical(item):
            if token in index:
                vec[index[token]]=vocab[token]
        a=vec[:len(vocab)]
        a/=max(np.linalg.norm(a),1.)
        # Fixed pre-request weights for question semantics, domain, prior action and raw scores.
        vec[-8:]=[*state[0][1:5]*.35, .6*state[1],.6*(not state[1]),
                  .55*(len(item["options"])==4),.5*(item["category"]=="human")]
    return x/np.linalg.norm(x,axis=1)[:,None]


def neighbors(query, bank, query_groups, bank_groups):
    near=query@bank.T
    near[np.asarray(query_groups)[:,None]==np.asarray(bank_groups)[None,:]]=-np.inf
    order=np.argsort(-near,axis=1,kind="stable")[:,:max(KS)]
    check(np.isfinite(np.take_along_axis(near,order,axis=1)).all(),"Too few independent neighbors")
    return order


def probabilities(gains, prior, beta, arm):
    # Exact maximizer of E[answer correctness] - beta * KL(policy || old).
    prior_logit=np.where(prior,1.,-1.)
    if arm=="RL":
        return expit(prior_logit+gains.mean(axis=1)/beta)
    # Matched supervised control: decisive neighbors supply action labels.
    pos=(gains>0).mean(axis=1)
    neg=(gains<0).mean(axis=1)
    lo=np.zeros(len(pos)); hi=np.ones(len(pos))
    for _ in range(42):
        p=(hi+lo)/2
        derivative=-pos/p+neg/(1-p)+beta*(np.log(p/(1-p))-prior_logit)
        hi=np.where(derivative>=0,p,hi);lo=np.where(derivative<0,p,lo)
    return (lo+hi)/2


def select_method(gains, near, states, y, arm):
    prior=np.array([r[1] for r in states])
    direct=np.array([r[2] for r in states])
    call=np.array([r[3] for r in states])
    candidates=[]
    for k in KS:
        for beta in BETAS:
            action=probabilities(gains[near[:,:k]],prior,beta,arm)>.5
            correct=int(np.sum(np.where(action,call,direct)==y))
            candidates.append(dict(k=k,beta=beta,correct=correct,requests=int(action.sum())))
    best=max(candidates,key=lambda c:(c["correct"],-c["requests"],c["k"],c["beta"]))
    return best,candidates


def run(prev,out):
    out.mkdir(parents=True,exist_ok=False)
    immutable(out/"protocol.json",dict(code=sha(__file__),prior_protocol=sha(prev/"protocol.json"),ks=KS,betas=BETAS,
              setup="exploratory after linear arm reproduced baseline; source-excluded training neighbors only; exact local policy improvement",
              choice="training correct, fewer calls, larger neighborhood, larger KL",official_test=False))
    train,dev=[joint.public_rows(joint.OLD,split) for split in ("train","dev")]
    groups=[i["source_group"] for i in train]; dg=[i["source_group"] for i in dev]
    check(not set(groups)&set(dg),"Source overlap")
    y=targets("train",train);vocab=encoder(train)
    for seed in SEEDS:
        print(seed,"fit",flush=True)
        states=data("train",seed,train)
        bank=encode(train,states,vocab)
        gains=(np.array([s[3] for s in states])==y).astype(int)-(np.array([s[2] for s in states])==y).astype(int)
        near=neighbors(bank,bank,groups,groups)
        policy={}
        for m in ARMS:
            best,all_scores=select_method(gains,near,states,y,m)
            policy[m]=dict(best=best,candidates=all_scores)
        np.savez_compressed(out/f"bank_{seed}.npz",bank=bank,gains=gains,groups=groups)
        immutable(out/f"policy_{seed}.json",dict(arms=policy,vocab=vocab,bank=sha(out/f"bank_{seed}.npz")))
        ds=data("dev",seed,dev)
        nn=neighbors(encode(dev,ds,vocab),bank,dg,groups)
        path=prev/f"blind_{seed}.json"
        check(sha(path)==load(prev/"seal.json")[str(seed)],"Parent packet changed")
        rows=[{k:v for k,v in r.items() if k in ("id","prior","direct","forced","parent","available")} for r in load(path)]
        for m in ARMS:
            cfg=policy[m]["best"]
            p=probabilities(gains[nn[:,:cfg["k"]]],np.array([s[1] for s in ds]),cfg["beta"],m)
            for r,item,s,prob in zip(rows,dev,ds,p,strict=True):
                check(r["id"]==item["id"] and (r["prior"],r["direct"],r["forced"])==s[1:],"Arm identity")
                request=bool(prob>.5)
                r[m]=dict(request=request,probability=float(prob),answer=s[3] if request else s[2])
        immutable(out/f"blind_{seed}.json",rows)
    immutable(out/"seal.json",{s:sha(out/f"blind_{s}.json") for s in SEEDS})
    y=targets("dev",dev);allstats={}; diffs={m:[] for m in ARMS}
    for seed in SEEDS:
        rows=load(out/f"blind_{seed}.json")
        old=np.array([r["parent"] for r in rows])==y; prior=np.array([r["prior"] for r in rows])
        table=dict(parent_correct=int(old.sum()),parent_requests=int(prior.sum()))
        for m in ARMS:
            hit=np.array([r[m]["answer"] for r in rows])==y
            ask=np.array([r[m]["request"] for r in rows])
            delta=hit.astype(int)-old.astype(int);diffs[m].append(delta)
            table[m]=dict(correct=int(hit.sum()),requests=int(ask.sum()),added=int(sum(ask&~prior)),skipped=int(sum(~ask&prior)),
                          fixed=int(sum(delta>0)),harmed=int(sum(delta<0)))
        allstats[seed]=table
    diffs["RL-CE"]=np.array(diffs["RL"])-np.array(diffs["CE"])
    immutable(out/"metrics.json",dict(seeds=allstats,paired=_bootstrap(dev,{m:np.mean(ds,axis=0) for m,ds in diffs.items()})))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
