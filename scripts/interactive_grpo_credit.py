"""Measure tool-action and answer credit in saved, on-policy GRPO rollouts.

Run with RUN smoke|full after the applicable audit. The result is an offline
first-update gradient analysis. It compares the actual reward with exact-answer
reward on the same samples. It does not predict a retrained model's decisions.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from interactive_grpo_data import CHAINS, base, put


def advantages(rewards):
    r=np.asarray(rewards,dtype=float)
    return (r-r.mean())/(r.std()+1e-6)


def logit_gradients(actions, sampled_logp, adv, n, default, total_draws=8):
    """Return exact outcome gradient L1, plus reference KL gradient L1 when identifiable."""
    ids=np.asarray(actions)
    p=np.full(n,np.nan)
    for a,z in zip(ids,sampled_logp,strict=True):
        value=math.exp(z)
        if np.isfinite(p[a]) and abs(p[a]-value)>1e-6:
            raise ValueError("Inconsistent behavior probability for a shared state")
        p[a]=value
    miss=np.isnan(p)
    remainder=1.-np.nansum(p)
    if remainder < -1e-5 or (not miss.any() and abs(remainder)>1e-5):
        raise ValueError("Impossible probability mass")
    remainder=max(remainder,0.)
    # Every unobserved answer has a task gradient with the same sign.
    observed=np.bincount(ids,weights=adv,minlength=n)
    mass=np.sum(adv)
    task=float((sum(abs(observed[~miss]-p[~miss]*mass))+abs(mass)*remainder)/(2*.8*total_draws))
    if miss.sum()>1:
        return task,None
    p[miss]=remainder
    q=np.ones(n)
    q[default]=math.exp(1/.8)
    q/=q.sum()
    positive=p>0
    log_ratio=np.zeros(n)
    log_ratio[positive]=np.log(p[positive]/q[positive])
    grad_kl=p*(log_ratio-np.dot(p,log_ratio))
    kl=.02*len(ids)*np.linalg.norm(grad_kl,ord=1)/(2*.8*total_draws)
    return task,float(kl)


def measure(t,n):
    moves=np.asarray(t["moves"],dtype=int)
    picks=np.asarray(t["picks"],dtype=int)
    old=np.asarray(t["old"])
    actual=advantages(t["rewards"])
    terminal=advantages(t["correct"])
    assert np.allclose(actual,t["advantages"],rtol=0,atol=1e-8) and len(moves)==8
    route,direct,asked=t["init"]
    route_l1,route_kl=logit_gradients(moves,old[:,0],actual,2,route)
    # Group-centered advantage sums to zero, so the unknown call probability cancels.
    call_gradient=float(np.dot(moves,actual)/(len(moves)*2*.8))
    binary_gradient=float(np.dot(moves,terminal)/(len(moves)*2*.8))
    answer_l1=answer_kl=0.
    complete=True
    state_moves=moves if t["available"] or direct!=asked else np.zeros_like(moves)
    for m in sorted(set(state_moves)):
        ix=state_moves==m
        value,kl=logit_gradients(picks[ix],old[ix,1],actual[ix],n,asked if m else direct)
        answer_l1+=value
        if kl is None:
            complete=False
        else:
            answer_kl+=kl
    favorable=int(asked==t["y"])-int(direct==t["y"])
    return dict(call_grad=call_gradient,correct_only_call_grad=binary_gradient,route_task_l1=route_l1,
                route_kl_l1=route_kl,answer_task_l1=answer_l1,answer_kl_l1=answer_kl if complete else None,
                favorable=favorable,bonus_draws=sum(x>1 for x in t["rewards"]))


def analyze(run,smoke):
    audit_name="smoke_verified.json" if smoke else "training_freeze.json"
    audit=base.load(run/audit_name)
    attrs={r["id"]:len(r["options"]) for r in base.load(run/"train.json")}
    by_seed={}
    out=run/"credit"/("smoke" if smoke else "full")
    out.mkdir(parents=True,exist_ok=True)
    with (out/"questions.tsv").open("w") as f:
        writer=None
        for seed in ([20261205] if smoke else CHAINS):
            path=run/(("smoke_" if smoke else "")+str(seed))/"grpo/steps"
            records=[]
            for step in sorted(path.glob("*.json")):
                for t in base.load(step)["trace"]:
                    row=dict(seed=seed,batch=int(step.stem)+1,id=t["id"],**measure(t,attrs[t["id"]]))
                    records.append(row)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row),delimiter="\t")
                        writer.writeheader()
                    writer.writerow(row)
            assert len(records)*8==audit["results"][str(seed)]["trajectories"]
            by_seed[seed]=dict(questions=len(records),nonzero_route=sum(abs(r["call_grad"])>1e-6 for r in records),
                altered_route_gradient=sum(abs(r["call_grad"]-r["correct_only_call_grad"])>1e-6 for r in records),
                reversed_route_gradient=sum(r["call_grad"]*r["correct_only_call_grad"]< -1e-10 for r in records),
                bonus_draws=sum(r["bonus_draws"] for r in records),
                full_answer_kl=sum(r["answer_kl_l1"] is not None for r in records),
                nonzero_answer=sum(r["answer_task_l1"]>1e-6 for r in records))
    put(out/"summary.json",dict(seeds=by_seed,audit=base.sha(run/audit_name),records=base.sha(out/"questions.tsv"),
        units="first-update logit gradients before parameter sharing; call_grad is reward-ascent direction"))
    print(by_seed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("scope",choices=("smoke","full"))
    args=parser.parse_args()
    analyze(args.run,args.scope=="smoke")
