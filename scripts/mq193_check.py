"""Reconstruct MQ193 held predictions, fold standardization and stationarity on CPU.

python -B scripts/mq193_check.py MQ180 MQ193_FIT PIN NEW_JSON
No numerical optimization or new model selection on CPU.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from mq180_check import columns, load
from mq180_fit import code as old_code
from mq180_data import sign, same, require, receipt, dump, mispair
from mq193_fit import PANEL, BASE, METHODS, table, code, TOL


def solution(folder,pin):
    require(receipt(folder,pin,code())["parent"]==PANEL,"panel receipt")
    f = table(folder/"held.npz")
    require(f["pred"].shape==(81097,3,3) and f["theta"].shape==(13,153,3) and
            f["mean"].shape==f["scale"].shape==(13,152) and
            all(np.isfinite(x).all() for x in f.values()),"fit arrays")
    cfg = json.loads((folder/"config.json").read_bytes())
    require(cfg["methods"]==list(METHODS) and cfg["tolerance"]==1e-8 and cfg["reg"]==.001
            and cfg["seed"]==20270102 and cfg["dtype"]=="float64","config")
    return f


def recompute(x,y,theta,order=None,joint=False):
    """Use per-view logistic losses and their normalized exponential weights."""
    raw = (x@theta[:-1])+theta[-1]
    z = -raw*y
    flat = np.logaddexp(0.,z)
    if joint:
        loss = flat if order is None else flat[order,np.arange(3)]
        norm = np.logaddexp.reduce(loss,axis=1)
        weights = np.exp(loss-norm[:,None])
        if order is not None:
            original = np.empty_like(weights)
            original[order,np.arange(3)] = weights
            weights = original
        f = (norm-np.log(3.)).mean()
    else:
        weights = 1./3.
        f = flat.mean()
    err = (-weights*y*np.exp(z-flat)/len(y)).reshape(-1)
    g = np.append(err@x.reshape(len(err),-1),err.sum())
    g[:-1] += .002*theta[:-1]
    return float(f+.001*theta[:-1].dot(theta[:-1])),g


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
    peaks = dict(margin=0.,standardization=0.,gradient=0.,objective=0.,gradient_gap=0.)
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
        y = sign(d["targets"][tr,:,0])
        sh = mispair(a["clip"][tr],np.ones(tr.sum(),bool))
        same(np.flatnonzero(tr)[sh],d["shift"][tr])
        for j,k in enumerate(METHODS):
            trace = stats["steps"][k]
            require(1<=len(trace)<=41 and trace[-1]["grad_inf"]<=TOL and trace[-1]["step"]==0,"convergence")
            require(abs(trace[0]["objective"]-np.log(2))<1e-12,"zero start")
            for u,v in zip(trace,trace[1:]):
                require(0<=u["cuts"]<=30 and u["step"]==2.**(-u["cuts"])
                        and v["objective"]<=u["objective"]-1e-4*u["step"]*u["decrement"]**2+2e-14,
                        "line search")
            obj,grad = recompute(train,y,w[:,j],sh if k=="T" else None,k!="I")
            g = float(abs(grad).max())
            peaks["gradient"] = max(peaks["gradient"],g)
            peaks["objective"] = max(peaks["objective"],abs(obj-trace[-1]["objective"]))
            peaks["gradient_gap"] = max(peaks["gradient_gap"],abs(g-trace[-1]["grad_inf"]))
    require(peaks["gradient"]<=TOL and peaks["objective"]<1e-10 and
            peaks["gradient_gap"]<1e-10 and peaks["margin"]<=1e-8,"CPU mismatch")
    result = dict(parent=pin,margins=int(f["pred"].size),maximum=peaks,
                  sign_disagreements=0,models=39,folds=13,views=243291)
    dump(out,result)
    print(result)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("old","folder","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    check(**vars(cli.parse_args()))
