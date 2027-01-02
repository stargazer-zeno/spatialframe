"""Compute locked MQ178 side and joint metrics for the four training scopes.

Called by mq178_score after sealing. Every comparison retains ties as misses.
Only the two all-image R vs L side tests enter the primary family.
"""
import numpy as np
from mq77_inputs import MODELS
from mq77_policy import require
from mq138_score import holm
from mq177_stats import grouped, SEED, REPS
from mq178_readout import METHODS

L, R, P = (METHODS.index(k) for k in ("L","R","P"))


def paired(pred, ref, y, box):
    correct, prior = (pred==y)&box, (ref==y)&box
    delta = correct.astype(int)-prior
    return dict(changed=int(sum(pred!=ref)),fixed=int(sum(delta>0)),harmed=int(sum(delta<0)),
                net=int(delta.sum()))


def summarize(v,y,g,box,full):
    n = len(g)
    require(n > 0 and v.shape == (n,2,len(METHODS)) and y.shape == box.shape == (n,)
            and np.isin(y,[-1,1]).all() and np.isin(v,[-1,0,1]).all() and box.dtype==bool, "axes")
    labels,ix,num = np.unique(g,return_inverse=True,return_counts=True)
    weights = np.array([1./num[i] for i in ix])/len(num)
    result = dict(n=n,groups=len(labels),box=int(sum(box)))
    for target,eligible in (("side",np.ones(n,bool)),("joint",box)):
        hit = (v == y[:,None,None]) & eligible[:,None,None]
        records = {}
        for j,m in enumerate(MODELS):
            rows = {}
            for a,k in enumerate(METHODS):
                pred = v[:,j,a]
                matches = hit[:,j,a]
                row = dict(correct=int(matches.sum()), empty=int(sum(pred==0)),
                           macro_pct=float(100*(matches@weights)))
                if a != L:
                    row["vs_L"] = paired(pred,v[:,j,L],y,eligible)
                if k == "R":
                    for b in ("N","P","C","X","D"):
                        row["vs_"+b] = paired(pred,v[:,j,METHODS.index(b)],y,eligible)
                    effects = matches.astype(int)-hit[:,j,L]
                    row["contrast"] = grouped(effects,g)
                    changes = np.bincount(ix,weights=effects)
                    row["macro_delta_pp"] = float(100*np.mean(changes/num))
                    row["noun_wins_ties_losses"] = [int(sum(changes>0)),int(sum(changes==0)),
                                                    int(sum(changes<0))]
                    if full:
                        row["by_noun"] = {str(name):dict(n=int(num[i]),
                            net=int(changes[i]),leave_pp=100*(int(sum(effects))-int(changes[i]))/
                            (n-int(num[i]))) for i,name in enumerate(labels)}
                rows[k] = row
            records[m] = rows
        missed = ~hit.any(1)
        common = {k:dict(both_missed=int(sum(missed[:,b])),
                         both_answered_missed=int(sum(missed[:,b] & (v[:,:,b]!=0).all(1))),
                         both_wrong_side=int(sum((v[:,:,b]==-y[:,None]).all(1))),
                         both_correct=int(sum(hit[:,:,b].all(1)))) for b,k in enumerate(METHODS)}
        result[target] = dict(models=records,common=common)
    return result


def partition(v, geom, y, box):
    l,r,p = v[:,L],v[:,R],v[:,P]
    masks = dict(agree=geom & (l==p),oppose=geom & (l*p<0),tie=geom & (l==0),absent=~geom)
    require(np.all(np.sum(list(masks.values()),0)==1), "overlap")
    out = {}
    for key,s in masks.items():
        out[key] = dict(n=int(sum(s)),box=int(sum(box[s])),L_missed=int(sum(l[s]!=y[s])),
                        side=paired(r[s],l[s],y[s],np.ones(sum(s),bool)),
                        joint=paired(r[s],l[s],y[s],box[s]))
    return out


def evaluate(x,y,box,ref):
    v,g,clean = x["votes"],x["group"],x["clean"]
    use = x["state"]==3
    require(len(y)==242 and sum(use)==128 and sum(clean)==210 and sum(use&clean)==108
            and len(set(g))==25 and (ref[~use]==0).all(), "support")
    scopes = {name:summarize(v[s],y[s],g[s],box[s],name=="all") for name,s in
              dict(all=np.ones(242,bool),dual=use,clean=clean,clean_dual=clean&use).items()}
    primary = [scopes["all"]["side"]["models"][k]["R"]["contrast"] for k in MODELS]
    for z,p in zip(primary,holm([z["p"] for z in primary]),strict=True):
        z["holm"] = float(p)
    parts = {k:partition(v[use,j],x["active"][use],y[use],box[use]) for j,k in enumerate(MODELS)}
    support = ref!=0
    return dict(scopes=scopes,partition=parts,reference=dict(available=int(sum(support)),
         aligned=int(sum(ref[support]==x["h"][support])),missing=int(sum(use&~support))),
         primary="all.side.R.vs_L",seed=SEED,resamples=REPS,evidence_verified=False)
