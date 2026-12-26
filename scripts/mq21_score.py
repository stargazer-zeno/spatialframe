"""Check sealed MQ21 fits, score paired differences and apply the two fixed gates.

Usage: python -B scripts/mq21_score.py MQ16 MQ17 MQ20 FIT NEW.json.
Publishes aggregate results only. Does not refit or select an arm.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require, verify
from mq16_features import MODES, REVISIONS, SEED
from mq16_score import Cluster, DRAWS, pairs
from mq20_score import validate as previous
from mq21_data import align
from mq21_fit import TRANSFER, OBSERVE, FOLDS


def validate(folder, t, a, d):
    base = previous(a,t/"fit")
    seal = load(folder/"seal.json")
    require(seal["plan"]==base["plan"] and seal["previous"]==digest(t/"fit/seal.json")
            and seal["sources"]==base["sources"] and seal["seed"]==SEED,"different inputs")
    for k in ("mq21_fit.py","mq21_data.py"):
        require(seal["code"][k]==digest(Path(__file__).with_name(k)), "code mismatch")
    expected = {f"{m}.{name}.npz" for m in REVISIONS for name in ("params","observe","single")}
    require(set(seal["files"])==expected, "output coverage")
    for name,sha in seal["files"].items():
        require(digest(folder/name)==sha, "changed fit")
    for m in REVISIONS:
        require(seal["models"][m]["interventions"]==digest(d/m/"seal.json"), "MQ17 drift")
    return seal


def read(folder,model,h,folds,t):
    def take(key):
        with np.load(folder/f"{model}.{key}.npz",allow_pickle=False) as src:
            return dict(src)
    params, single, observed = take("params"),take("single"),take("observe")
    require(set(single)==set(TRANSFER) and set(observed)==set(OBSERVE), "conditions missing")
    for group,n in ((single,len(folds)),(observed,184)):
        for v in group.values():
            require(v.shape==(n,2) and np.isfinite(v).all(),"invalid array")
    with np.load(t/"fit"/f"{model}.predictions.npz",allow_pickle=False) as src:
        require(np.allclose(single["base"],src["image"],rtol=0,atol=1e-8), "MQ16 head")
    for i,mode in enumerate(("native","swap")):
        x=h[MODES.index(mode),:,-1].astype(float)
        for k in FOLDS:
            use=folds==k
            for name in TRANSFER:
                w=params[f"head_{k}_{name}"]
                require(np.allclose(x[use]@w[:-1]+w[-1],single[name][use,i],rtol=0,atol=1e-8),
                        "single-view mismatch")
    require(np.allclose(observed["plus"]+observed["minus"],2*observed["calibrated"],
                        rtol=0,atol=1e-10),"sign symmetry")
    gamma = [float(params[f"observe_{k}_plus"][-1]) for k in FOLDS]
    return single,observed,gamma


def error_effect(cluster, base, new):
    diff=base-new
    draws=(cluster.w @ np.bincount(cluster.idx,weights=diff))/cluster.ns
    return dict(reduction=float(diff.mean()), ci=np.percentile(draws,[2.5,97.5]).tolist())


def stats(v,y):
    hit=(v*y[:,None])>0
    loss=np.mean((v-y[:,None])**2,axis=1)
    by_side=[hit[y==k].mean(0) for k in (-1,1)]
    return dict(n=len(y),left=int((y<0).sum()),both=int(hit.all(1).sum()),
                correct=hit.sum(0).tolist(),balanced=np.mean(by_side,axis=0).tolist(),
                changed=int((np.sign(v[:,0])!=np.sign(v[:,1])).sum()),
                ties=int((v==0).sum()),mse=float(loss.mean()))


def compare(scores,y,questions):
    cluster=Cluster(questions)
    losses={k:np.mean((v-y[:,None])**2,axis=1) for k,v in scores.items()}
    hits={k:(s*y[:,None]>0).all(1) for k,s in scores.items()}
    diffs={}
    for k in scores:
        if k!="plus":
            diffs[k]=dict(both=cluster.diff(hits["plus"],hits[k]),
                          error=error_effect(cluster,losses[k],losses["plus"]))
    return diffs


def extra_gate(reports,diffs):
    loss=diffs["calibrated"]["error"]
    return dict(mse=loss["reduction"]>0 and loss["ci"][0]>0,
                gain=all(diffs[k]["both"]["delta_pp"]>=3 for k in ("base","calibrated")),
                controls=all(reports["plus"]["all"]["both"]>reports[k]["all"]["both"]
                             for k in OBSERVE if k not in ("base","calibrated","plus")))


def observe(scores,y,questions,arm):
    reports={k:dict(all=stats(v,y),same_batch=stats(v[~arm],y[~arm]),
                    separate_batch=stats(v[arm],y[arm])) for k,v in scores.items()}
    diffs=compare(scores,y,questions)
    checks=extra_gate(reports,diffs)
    return dict(arms=reports,plus_vs=diffs,checks=checks,passes=all(checks.values()))


def train_gate(reports,diffs):
    primary=diffs["base"]["both"]
    return dict(gain=primary["delta_pp"]>=3, interval=primary["ci_pp"][0]>0,
                controls=all(reports["plus"]["hand"]["both"]>reports[k]["hand"]["both"]
                             for k in TRANSFER if k not in ("base","plus")),
                uncovered=reports["plus"]["uncovered"]["both"]>=reports["base"]["uncovered"]["both"],
                all_questions=reports["plus"]["all"]["both"]>=reports["base"]["all"]["both"],
                hand_pairs=reports["plus"]["four_hand"]>=reports["base"]["four_hand"])


def single(scores,y,questions,hand,limbs,ids,ix):
    cover=np.zeros(len(y),bool)
    cover[ids]=True
    require(hand[ids].all() and hand.sum()==324 and len(ids)==184,"hand groups")
    subset=hand[ix[:,0]]
    reports={}
    for k,v in scores.items():
        ok=(v*y[:,None]>0).all(1)
        four=ok[ix].all(1)
        blind=hand&~cover
        reports[k]=dict(all=stats(v,y),hand=stats(v[hand],y[hand]),covered=stats(v[cover],y[cover]),
                        uncovered=stats(v[blind],y[blind]),four_all=int(four.sum()),
                        four_hand=int(four[subset].sum()),four_limbs=int(four[limbs[ix[:,0]]].sum()),
                        changed_from_base=int((np.sign(v[hand])!=np.sign(scores["base"][hand])).sum()))
    diffs=compare({k:v[hand] for k,v in scores.items()},y[hand],questions[hand])
    checks=train_gate(reports,diffs)
    return dict(arms=reports,plus_vs=diffs,checks=checks,passes=all(checks.values()))


def score(a,d,t,folder):
    seal=validate(folder,t,a,d)
    rows,index,y,folds,archives,_=verify(a)
    _,ids,arm,info=align(d,rows,index,folds)
    require(info==seal["photos"],"changed alignment")
    primary=load(Path("reports/mq17_identity/primary.json"))["models"]
    baseline=load(Path("reports/mq19_pairs/evaluation.json"))["models"]
    q=np.array([r["question"] for r in rows])
    hand=np.array([v["part"]=="hand" for v in index])
    limbs=np.array([r['part'] in ('hand','arm','leg','foot') for r in index])
    ix=pairs(rows,y)
    require(len(ix)==175 and hand[ix[:,0]].sum()==17 and limbs[ix[:,0]].sum()==42,"matched questions drift")
    out=dict(seed=SEED,draws=DRAWS,inputs=info,code=seal["code"],sources=seal["sources"],
             models={},score=digest(Path(__file__)))
    for m,(h,*_) in archives.items():
        x,z,gamma=read(folder,m,h,folds,t)
        obs=observe(z,y[ids],q[ids],arm)
        obs["coefficients"]=gamma
        transfer=single(x,y,q,hand,limbs,ids,ix)
        ref=primary[m]["readout"]["hand"]["hand"]
        require(obs["arms"]["base"]["all"]["both"]==ref["clean_both"],"MQ17 count")
        prior=baseline[m]["arms"]["dual"]["groups"]
        for k in ("all","hand"):
            require(transfer["arms"]["base"][k]["both"]==prior[k]["dual_hits"]
                    and transfer["arms"]["base"]["four_"+k]==prior[k]["four"],"MQ19 count")
        out["models"][m]=dict(extra=obs,single=transfer,
                              batch_changes=int((np.sign(x["base"][ids])!=np.sign(z["base"])).sum()))
    out["passes"]={k:all(r[k]["passes"] for r in out["models"].values())
                   for k in ("extra","single")}
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("a","d","t","folder","out"):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    result=score(args.a,args.d,args.t,args.folder)
    dump(args.out,result)
    print(args.out,result["passes"])
    for model,item in result["models"].items():
        for route,primary in (("extra","all"),("single","hand")):
            print(model,route,{k:v[primary]["both"] for k,v in item[route]["arms"].items()})
