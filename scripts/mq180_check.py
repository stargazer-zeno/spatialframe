"""Reproduce all MQ180 held-out predictions on CPU without using GPU moments.

python -B scripts/mq180_check.py PANEL RUN PIN NEW_JSON
The per-subject contributions use raw columns and pairwise differences.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from mq180_data import receipt, versions, sign, same, dump, require
from mq180_fit import code, MODELS

close = np.testing.assert_allclose


def load(panel,run,pin):
    meta = receipt(run,pin,code())
    receipt(panel,meta["parent"],versions())
    cfg = json.loads((run/"config.json").read_text())
    folds = json.loads((run/"work.json").read_text())["folds"]
    require(cfg["models"]==list(MODELS) and cfg["ridge"]==.001 and cfg["variance_weight"]==1.
            and cfg["dtype"]=="float64" and len(folds)==13,"fit metadata")
    with np.load(run/"held.npz",allow_pickle=False) as f:
        fit = dict(f)
    with np.load(panel/"fit.npz",allow_pickle=False) as f:
        d = dict(f)
    with np.load(panel/"aux.npz",allow_pickle=False) as f:
        a = dict(f)
    n = len(d["subject"])
    require(fit["pred"].shape==(n,3,5,2) and fit["weights"].shape==(13,152,5,2)
            and all(np.isfinite(t).all() for t in fit.values()),"outputs")
    for i,fold in enumerate(folds):
        mask = d["subject"]==i
        same([fold["held"],fold["test_times"],fold["train_times"]],
             [i,sum(mask),sum(~mask & d["complete"])])
    same(fit["pred"][:,:,1,0],fit["pred"][:,:,2,0])
    same(fit["pred"][:,:,1,0],fit["pred"][:,:,3,0])
    same(fit["pred"][:,:,4,1],fit["pred"][:,:,2,1])
    return d,a,fit


def columns(x):
    return np.concatenate([x]+[x[...,i:i+1]*x[...,i:] for i in range(16)],axis=-1)


def dispersion(x):
    return sum(t.T@t for t in (x[:,1]-x[:,0],x[:,0]-x[:,2],x[:,2]-x[:,1]))/3.


def block(x,y,shuf):
    f = x.reshape(-1,152)
    t = y.reshape(-1,2)
    return len(f),f.sum(0),t.sum(0),f.T@f,f.T@t,dispersion(x),dispersion(shuf)


def refit(parts):
    # Raw slopes solve with a diagonal penalty proportional to column variance.
    n,s,t,g,h,d,w = (sum(chunk) for chunk in zip(*parts,strict=True))
    gram = g-np.outer(s,s)/n
    cross = h-np.outer(s,t)/n
    scale = np.sqrt(np.maximum(0,np.diag(gram)/n))
    scale[scale<1e-8] = 1.
    gram = gram+n*.001*np.diag(scale**2)
    solve = np.linalg.solve
    q = solve(gram,cross)
    lin = np.zeros_like(q)
    lin[:16] = solve(gram[:16,:16],cross[:16])
    full = solve(gram+d,cross)
    body = np.column_stack((q[:,0],full[:,1]))
    control = np.column_stack((q[:,0],solve(gram+w,cross[:,1])))
    return s/n,scale,t/n,np.stack((lin,q,body,control,full),axis=1)


def validate(d,a,fit):
    ids = d["subject"]
    table = np.zeros_like(d["shift"])
    for clip in range(390):
        rows = np.flatnonzero(a["clip"]==clip)
        same(a["frame"][rows],np.arange(len(rows)))
        require(len(set(ids[rows]))==1,"clips split")
        table[rows] = rows[:,None]
        i = rows[d["complete"][rows]]
        if len(i):
            j = np.arange(len(i))[:,None]+np.array([0,len(i)//3,(2*len(i))//3])
            table[i] = i[j%len(i)]
    same(d["shift"],table)
    parts = []
    for subject in range(13):
        idx = np.flatnonzero((ids==subject)&d["complete"])
        x = columns(d["features"][idx])
        u = columns(d["features"][table[idx],np.arange(3)])
        parts.append(block(x,d["targets"][idx],u))
    error = 0.
    for i in range(13):
        mean,scale,intercept,slopes = refit(parts[:i]+parts[i+1:])
        close(mean,fit["mean"][i],rtol=1e-9,atol=1e-10)
        close(scale,fit["scale"][i],rtol=1e-8,atol=1e-9)
        close(intercept,fit["offset"][i],rtol=1e-9,atol=1e-8)
        close(slopes*scale[:,None,None],fit["weights"][i],rtol=1e-7,atol=1e-6)
        test = ids==i
        x = columns(d["features"][test])-mean
        ref = (x@slopes.reshape(152,10)).reshape(len(x),3,5,2)+intercept
        ref[~d["good"][test]] = 0.
        z = fit["pred"][test]
        error = max(error,float(np.max(abs(z-ref))))
        close(ref,z,rtol=0,atol=1e-5)
        same(sign(ref),sign(z))
    return dict(folds=13,predictions=int(fit["pred"].size),
                max_gap_mm=error,sign_changes=0,training_columns=152,shift_verified=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("panel","run","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    args = cli.parse_args()
    summary = validate(*load(args.panel,args.run,args.pin))
    print(summary)
    dump(args.out,summary)
