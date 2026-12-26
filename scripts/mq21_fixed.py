"""MQ21 supplemental fixed-strength contrasts on frozen MQ17 hand scores.

Usage: python -B scripts/mq21_fixed.py MQ16 MQ17 MQ20 NEW.json.
See reports/mq21_perturbation/related.md. No calibration or trial selection.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_features import SEED, REVISIONS
from mq16_fit import require, load, verify
from mq16_score import Cluster, DRAWS
from mq17_score import archive
from mq20_score import validate
from mq21_data import align
from mq21_fit import heads_for, FOLDS
from mq21_score import stats


def contrasts(o,r,c):
    return dict(original=o, hand=2*o-r, neighbor=2*o-c, local=o+(c-r),
                reverse=o-(c-r), five=(o+2*r+2*c)/5)


def summarize(values,y,cluster):
    hit = lambda v: (v*y[:,None]>0).all(1)
    original = values["original"]
    result = {}
    for name,v in values.items():
        require(v.shape==(len(y),2) and np.isfinite(v).all(),"invalid contrast")
        detail = stats(v,y)
        del detail["mse"]  # native and probe scores have different scales
        detail["vs_original"] = cluster.diff(hit(v),hit(original))
        result[name] = detail
    return result


def native(options):
    require(options.shape[-2:]==(2,2),"expected two orders and two letters")
    return (options[...,1]-options[...,0])*np.array([1.,-1.])


def project(t,model,keys,z,h,folds):
    location = {tuple(k):i for i,k in enumerate(keys)}
    names = ("original","hand0","hand1","hand_ref0","hand_ref1")
    ix = np.array([[[location[i,m,j] for j in (0,1)] for m in names] for i in range(len(folds))])
    require(len(np.unique(ix))==ix.size,"repeated observation")
    letters = native(z[ix,:2])
    readout = np.full(ix.shape,np.nan)
    with np.load(t/"fit"/f"{model}.parameters.npz",allow_pickle=False) as src:
        for k in FOLDS:
            selected = folds==k
            head = heads_for(src,[j for j in FOLDS if j!=k])
            readout[selected] = h[ix[selected],-1].astype(float)@head[:-1]+head[-1]
    for key,v in (("letters",letters),("readout",readout)):
        yield key, contrasts(v[:,0],v[:,1:3].mean(1),v[:,3:5].mean(1))


def score(a,d,t):
    validate(a,t/"fit")
    rows,index,y,folds,_,_ = verify(a)
    items,ids,_,info = align(d,rows,index,folds)
    primary = load(Path("reports/mq17_identity/primary.json"))["models"]
    cluster = Cluster(np.array([rows[i]["question"] for i in ids]))
    out = dict(seed=SEED,draws=DRAWS,code=digest(Path(__file__)),inputs=info,
               previous=digest(t/"fit/seal.json"),models={})
    for model in REVISIONS:
        keys,z,h,meta = archive(d,model,items)
        require(meta==primary[model]["archive"],"wrong source")
        result = {}
        for k,values in project(t,model,keys,z,h,folds[ids]):
            result[k] = summarize(values,y[ids],cluster)
            require(result[k]["original"]["both"]==primary[model][k]["hand"]["hand"]["clean_both"],
                    "MQ17 baseline mismatch")
        out["models"][model] = result
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("a","d","t","out"):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    result = score(args.a,args.d,args.t)
    dump(args.out,result)
    for model,groups in result["models"].items():
        for k,items in groups.items():
            print(model,k,{m:v["both"] for m,v in items.items()})
