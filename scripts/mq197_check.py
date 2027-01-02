"""Reconstruct MQ197 held predictions, fold standardization and stationarity on CPU.

python -B scripts/mq197_check.py MQ180 MQ197_FIT PIN NEW_JSON
No numerical optimization or new model selection on CPU.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from mq180_check import columns, load
from mq180_fit import code as old_code
from mq180_data import sign, same, require, receipt, dump, mispair
from mq193_fit import PANEL, BASE, table
from mq197_fit import METHODS, code, TOL, GEOMETRY, vectors


def solution(folder,pin):
    require(receipt(folder,pin,code())["parent"]==GEOMETRY,"panel receipt")
    f = table(folder/"held.npz")
    require(f["pred"].shape==(81097,3,4,3) and f["theta"].shape==(13,153,4,3) and
            f["mean"].shape==f["scale"].shape==(13,152) and
            all(np.isfinite(x).all() for x in f.values()),"fit arrays")
    cfg = json.loads((folder/"config.json").read_bytes())
    require(cfg["methods"]==list(METHODS) and cfg["tolerance"]==1e-7 and cfg["reg"]==.001
            and cfg["seed"]==20270102 and cfg["dtype"]=="float64","config")
    return f


def recompute(x,y,theta,back,key,order=None):
    """Directly differentiate per-time residuals in camera and world coordinates."""
    require(key in METHODS and (key=="T")==(order is not None),"control")
    n = len(x)*3
    u = x.reshape(n,x.shape[-1])
    pred = (u@theta[:-1]+theta[-1]).reshape(y.shape)
    e = pred-y
    obj = (e*e).sum()/n+.001*(theta[:-1]**2).sum()
    if key!="C":
        world = np.einsum("tvi,tvij->tvj",pred,back)
        if order is not None:
            world = world[order,np.arange(3)]
        if key=="D":
            residual = world*(2./3.)
        else:
            residual = world-world.mean(axis=1,keepdims=True)
        obj += (world*residual).sum()/n
        if order is not None:
            restored = np.empty_like(residual)
            restored[order,np.arange(3)] = residual
            residual = restored
        e += np.einsum("tvj,tvij->tvi",residual,back)
    g = (u.T@e.reshape(n,3))*(2./n)+.002*theta[:-1]
    grad = np.vstack([g,2*e.mean(axis=(0,1))])
    return float(obj),grad


def checked_inputs(old,folder,pin):
    f = solution(folder,pin)
    d,a,p = load(old/"panel",old/"fit",BASE)
    require(receipt(old/"fit",BASE,old_code())["parent"]==PANEL,"historical model")
    same(d["shift"],mispair(a["clip"],d["complete"]))
    same(d["subject"][d["shift"]],np.repeat(d["subject"][:,None],3,1))
    same(a["clip"][d["shift"]],np.repeat(a["clip"][:,None],3,1))
    return d,a,p,f,vectors(folder.parent/"panel",d)


def check(old,folder,pin,out):
    d,a,p,f,data = checked_inputs(old,folder,pin)
    x = columns(d["features"])
    people = d["subject"]
    records = json.loads((folder/"work.json").read_bytes())["folds"]
    require(len(records)==13,"fold count")
    ref = p["pred"][:,:,1,0]
    baseline = float(abs((-f["pred"][:,:,0,2])-ref).max())
    same(sign(ref),sign((-f["pred"][:,:,0,2])))
    require(baseline<=1e-6,"MQ180 Q mismatch")
    peaks = dict(baseline=baseline,margin=0.,standardization=0.,gradient=0.,objective=0.,gradient_gap=0.)
    for i,stats in enumerate(records):
        tr = (people!=i)&d["complete"]
        te = people==i
        same([stats["held"],stats["train"],stats["test"]],[i,tr.sum(),te.sum()])
        require(len(set(people[tr]))==12 and not tr[te].any(),"leakage")
        train = x[tr]
        mu = train.mean((0,1))
        sd = train.std((0,1))
        sd[sd<1e-8] = 1.
        for z,k in ((mu,"mean"),(sd,"scale")):
            for model in (p,f):
                np.testing.assert_allclose(z,model[k][i],atol=1e-10,rtol=1e-10)
                peaks["standardization"] = max(peaks["standardization"],float(abs(z-model[k][i]).max()))
        train -= mu
        train /= sd
        w = f["theta"][i]
        pred = (((x[te]-mu)/sd)@w[:-1].reshape(152,12)).reshape(te.sum(),3,4,3)+w[-1]
        same(sign(pred),sign(f["pred"][te]))
        peaks["margin"] = max(peaks["margin"],float(abs(pred-f["pred"][te]).max()))
        y = data["y"][tr]
        back = data["back"][people[tr]]
        sh = mispair(a["clip"][tr],np.ones(tr.sum(),bool))
        same(np.flatnonzero(tr)[sh],d["shift"][tr])
        for j,k in enumerate(METHODS):
            rec = stats["solutions"][k]
            require(rec["grad_inf"]<=TOL and rec["intercept"]==w[-1,j].tolist(),"fit trace")
            obj,grad = recompute(train,y,w[:,j],back,k,sh if k=="T" else None)
            require(np.isfinite(grad).all() and np.isfinite(obj),"CPU check")
            g = float(abs(grad).max())
            peaks["gradient"] = max(peaks["gradient"],g)
            peaks["objective"] = max(peaks["objective"],abs(obj-rec["objective"]))
            peaks["gradient_gap"] = max(peaks["gradient_gap"],abs(g-rec["grad_inf"]))
        print("checked",i,peaks["gradient"],flush=True)
    require(peaks["gradient"]<=TOL and peaks["objective"]<=1e-6 and
            peaks["margin"]<=1e-6,"CPU mismatch")
    result = dict(parent=pin,coordinates=int(f["pred"].size),maximum=peaks,
                  sign_disagreements=0,historical_sign_disagreements=0,models=52,folds=13,views=243291)
    dump(out,result)
    print(result)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("old","folder","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    check(**vars(cli.parse_args()))
