"""Sensitivity checks accompanying MQ16, separate from the decision rule.

Usage: python -B scripts/mq16_checks.py RUN FIT PRIMARY NEW.json. Checks
out-of-fold weight replay, alternate option order and within-prompt ranking.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_features import MODES, SEED
from mq16_fit import FAMILIES, REVISIONS, DEPTHS, verify, code, require, load, components
from mq16_score import Cluster, pairs, arm


def rank(rows,y,margins):
    """Macro AUC over all cross-label combinations within exact prompts."""
    pools=defaultdict(lambda:([],[]))
    for i,r in enumerate(rows):
        pools[(r["question"],tuple(r["options"]))][int(y[i]>0)].append(i)
    pools={k:v for k,v in pools.items() if all(v)}
    clusters=Cluster([k[0] for k in pools])
    out={}
    for name,z in margins.items():
        rates=[]
        for a,b in pools.values():
            gap=z[b,None]-z[a]
            rates.append(((gap>0)+.5*(gap==0)).mean())
        stats=clusters.w@np.bincount(clusters.idx,weights=rates)/clusters.ns
        out[name]=dict(auc=float(np.mean(rates)),ci=np.percentile(stats,[2.5,97.5]).tolist())
    return dict(templates=len(pools),rows=sum(len(a)+len(b) for a,b in pools.values()),
                comparisons=sum(len(a)*len(b) for a,b in pools.values()),scores=out)


def replay(h,weights,margins,folds):
    """Rebuild each test decision using only its own held-out model."""
    residual=0.
    for d,depth in enumerate(DEPTHS):
        for suffix,mode in (("","native"),("_text","text"),("_noimg","text"),("_word","word")):
            key=depth+suffix
            for k in range(4):
                wk=weights[(depth if suffix=="_noimg" else key)+"_"+str(k)]
                r=folds==k
                pred=h[MODES.index(mode),r,d].astype(float)@wk[:-1]+wk[-1]
                residual=max(residual,float(np.max(abs(pred-margins[key][r]))))
    for key in ("pen_X","pen_Y","pen_P","pen_XY","pen_roll"):
        for k in range(4):
            wk=weights[key+"_"+str(k)]
            r=folds==k
            pred=h[0,r,-1].astype(float)@wk[:-1]+wk[-1]
            residual=max(residual,float(np.max(abs(pred-margins[key][r]))))
    require(residual<1e-7,"weight replay error")
    return residual


def sensitivity(h,weights,margins,y,folds,ix):
    base={}
    axes=components(*(h[MODES.index(mode),:,-1].astype(float) for mode in ("native","h","r","v")))
    for key in ("last","pen_X","pen_Y","pen_P","pen_XY","pen_roll"):
        response={k:np.zeros(len(y)) for k in axes}
        noimg=np.zeros(len(y))
        swap=np.zeros(len(y))
        for k in range(4):
            wk=weights[key+"_"+str(k)]
            r=folds==k
            for name,mat in axes.items():
                response[name][r]=mat[r]@wk[:-1]
            for mode,out in (("text",noimg),("swap",swap)):
                out[r]=h[MODES.index(mode),r,-1].astype(float)@wk[:-1]+wk[-1]
        p=np.sign(margins[key])
        base[key]=dict(axis_mse={name:float((v*v).mean()) for name,v in response.items()},
                       swap=arm(np.sign(swap),y,ix),noimg=arm(np.sign(noimg),y,ix),
                       both_orders=int(((p==y)&(np.sign(swap)==y)).sum()),
                       swap_changes=int((p!=np.sign(swap)).sum()))
    return base


def audit(run,fit,primary):
    rows,idx,y,folds,archives,_=verify(run)
    doc=load(primary)
    require(doc["fit"]==load(fit/"seal.json") and doc["score_code"]==code("score"),"unsealed primary")
    for p,sig in doc["fit"]["files"].items():
        require(digest(fit/p)==sig,"fit drift")
    ix=pairs(rows,y)
    require(all(idx[i]["group"]!=idx[j]["group"] and rows[i]["sha"]!=rows[j]["sha"]
                and folds[i]==folds[j] for i,j in ix),"paired source overlap")
    out={}
    for model,(h,z,*_) in archives.items():
        with np.load(fit/(model+".margins.npz")) as f:
            margins=dict(f)
        with np.load(fit/(model+".weights.npz")) as f:
            weights=dict(f)
        for key,m in margins.items():
            require(doc["models"][model]["arms"][key]==arm(np.sign(m),y,ix),"primary mismatch")
        text=margins["text"]
        a,b=ix.T
        part=np.array([d["part"] for d in idx])
        subset={}
        for tag,mask in (("ear_eye",np.isin(part[a],["ear","eye"])),("other",~np.isin(part[a],["ear","eye"]))):
            subset[tag]=dict(n=int(mask.sum()),both={k:int(((v[a[mask]]<0)&(v[b[mask]]>0)).sum())
                                                      for k,v in margins.items()})
        out[model]=dict(max_replay_error=replay(h,weights,margins,folds),
            rank=rank(rows,y,margins),order=sensitivity(h,weights,margins,y,folds,ix),
            text_pair_diff_max=float(np.abs(text[a]-text[b]).max()),
            text_pair_prediction_changes=int((np.sign(text[a])!=np.sign(text[b])).sum()),
            paired_parts=subset)
    return dict(models=out,code=code("checks"),seed=SEED)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("run","fit","primary","out"):
        p.add_argument(field,type=Path)
    args=p.parse_args()
    result=audit(args.run,args.fit,args.primary)
    dump(args.out,result)
    for m,v in result["models"].items():
        print(m,v["max_replay_error"],v["rank"]["scores"]["last"])
