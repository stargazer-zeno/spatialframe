"""Reconstruct MQ194 held predictions, fold standardization and stationarity on CPU.

python -B scripts/mq194_check.py MQ180 MQ194_FIT PIN NEW_JSON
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
from mq194_fit import METHODS, code, TOL


def solution(folder,pin):
    require(receipt(folder,pin,code())["parent"]==PANEL,"panel receipt")
    f = table(folder/"held.npz")
    require(f["pred"].shape==(81097,3,6) and f["theta"].shape==(13,153,6) and
            f["mean"].shape==f["scale"].shape==(13,152) and
            all(np.isfinite(x).all() for x in f.values()),"fit arrays")
    cfg = json.loads((folder/"config.json").read_bytes())
    require(cfg["methods"]==list(METHODS) and cfg["tolerance"]==1e-7 and cfg["reg"]==.001
            and cfg["seed"]==20270102 and cfg["dtype"]=="float64","config")
    return f


def recompute(x,y,theta,key,order=None):
    """Use direct residual projection. Return derivatives in original view order."""
    require(key in METHODS and (key=="T")==(order is not None),"control")
    u = x.reshape(-1,x.shape[2])
    e = (u@theta[:-1]+theta[-1]).reshape(y.shape)-y
    if order is not None:
        e,y = (v[order,np.arange(3)] for v in (e,y))
    direction = y if key!="S" else np.sign(y)
    length = np.linalg.norm(direction,axis=1,keepdims=True)
    unit = direction/np.where(length>0,length,1.)
    along = (e*unit).sum(1,keepdims=True)*unit
    if key=="D":
        proj = (unit*unit)*e
        w = (2*e-proj)/(5./3.)
    elif key=="R":
        w = (e+along)*.75
    elif key=="C":
        w = e.copy()
    else:
        w = (e+(e-along))*(3./5.)
    w[length[:,0]==0] = e[length[:,0]==0]
    obj = np.mean(e*w)+.001*(theta[:-1]@theta[:-1])
    if order is not None:
        restored = np.empty_like(w)
        restored[order,np.arange(3)] = w
        w = restored
    grad = np.append(w.ravel()@u,w.sum())*(2./w.size)
    grad[:-1] += .002*theta[:-1]
    return float(obj),grad


def checked_inputs(old,folder,pin):
    f = solution(folder,pin)
    d,a,p = load(old/"panel",old/"fit",BASE)
    require(receipt(old/"fit",BASE,old_code())["parent"]==PANEL,"historical model")
    same(d["shift"],mispair(a["clip"],d["complete"]))
    same(d["subject"][d["shift"]],np.repeat(d["subject"][:,None],3,1))
    same(a["clip"][d["shift"]],np.repeat(a["clip"][:,None],3,1))
    return d,a,p,f


def check(old,folder,pin,out):
    d,a,p,f = checked_inputs(old,folder,pin)
    x = columns(d["features"])
    people = d["subject"]
    records = json.loads((folder/"work.json").read_bytes())["folds"]
    require(len(records)==13,"fold count")
    ref = p["pred"][:,:,1,0]
    baseline = float(abs(f["pred"][:,:,0]-ref).max())
    same(sign(ref),sign(f["pred"][:,:,0]))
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
        pred = ((x[te]-mu)/sd)@w[:-1]+w[-1]
        same(sign(pred),sign(f["pred"][te]))
        peaks["margin"] = max(peaks["margin"],float(abs(pred-f["pred"][te]).max()))
        y = d["targets"][tr,:,0]
        sh = mispair(a["clip"][tr],np.ones(tr.sum(),bool))
        same(np.flatnonzero(tr)[sh],d["shift"][tr])
        for j,k in enumerate(METHODS):
            rec = stats["solutions"][k]
            require(rec["grad_inf"]<=TOL and rec["intercept"]==w[-1,j],"fit trace")
            obj,grad = recompute(train,y,w[:,j],k,sh if k=="T" else None)
            require(np.isfinite(grad).all() and np.isfinite(obj),"CPU check")
            g = float(abs(grad).max())
            peaks["gradient"] = max(peaks["gradient"],g)
            peaks["objective"] = max(peaks["objective"],abs(obj-rec["objective"]))
            peaks["gradient_gap"] = max(peaks["gradient_gap"],abs(g-rec["grad_inf"]))
        print("checked",i,peaks["gradient"],flush=True)
    require(peaks["gradient"]<=TOL and peaks["objective"]<=1e-6 and
            peaks["margin"]<=1e-6,"CPU mismatch")
    result = dict(parent=pin,margins=int(f["pred"].size),maximum=peaks,
                  sign_disagreements=0,historical_sign_disagreements=0,models=78,folds=13,views=243291)
    dump(out,result)
    print(result)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("old","folder","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    check(**vars(cli.parse_args()))
