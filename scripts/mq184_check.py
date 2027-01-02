"""Recompute calibration on CPU by explicitly averaging nine corrupted designs.

python -B scripts/mq184_check.py PANEL PIN RUN FIT_PIN NEW_JSON
Compute training moments separately, verify coefficients and every held-out margin.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from mq180_check import columns
from mq184_data import read, dump, receipt, require, sign, same, versions
from mq184_fit import code


def explicit(v,s,r,a,p):
    """Each effective design is the full clean design times a diagonal matrix."""
    n,d = v.shape
    design = np.concatenate([v*s[:,0,None],v*s[:,1,None]],axis=1)
    xx,xy = design.T@design/n,design.T@r/n
    moment = np.eye(2*d)*.001
    cross = np.zeros(2*d)
    law = {0:1-a,-1:a*p,1:a*(1-p)}
    for i,j in itertools.product(law,repeat=2):
        m = np.repeat([i,j],d)
        prob = law[i]*law[j]
        moment += prob*xx*np.outer(m,m)
        cross += prob*xy*m
    return np.linalg.solve(moment,cross).reshape(2,d)


def validate(panel,pin,run,fit,out):
    receipt(panel,pin,versions())
    require(receipt(run,fit,code())["parent"]==pin,"parent")
    cfg = json.loads((run/"config.json").read_bytes())
    require(cfg["methods"]==["D","R","Y","T","F"] and cfg["keep"]==.75 and
            cfg["flip"]==.20 and cfg["ridge"]==.001,"design")
    x,e,b = read(panel/"train.npz"),read(panel/"eval.npz"),read(run/"learned.npz")
    cost = json.loads((run/"work.json").read_bytes())
    require(len(cost["folds"])==13 and b["beta"].shape==(13,5,2,17),"folds")
    same(x["camera"],e["target"][...,0])
    same(x["delayed"],x["s"][e["donor"]])
    for k in ("base","amplitude","beta"):
        require(np.isfinite(b[k]).all(),"numeric output")
    np.testing.assert_allclose(b["base"],e["held"],rtol=0,atol=1e-7)
    same(sign(b["base"]),sign(e["held"]))
    signs = np.array(list(itertools.product((-1,0,1),repeat=2)))
    raw = columns(x["x"].reshape(-1,16))
    ids = np.repeat(x["subject"],3)
    peak,amp_err,pred_err = 0.,0.,0.
    for h,meta in enumerate(cost["folds"]):
        tr = ids!=h
        te = ~tr
        same([h,tr.sum(),te.sum()],[meta["held"],meta["train"],meta["test"]])
        # Only coefficients with this held-out identity are used for the residual.
        mu,sd = x["mean"][h],x["scale"][h]
        v = np.column_stack([np.ones(len(raw)),(raw[:,:16]-mu[:16])/sd[:16]])
        beta = x["weights"][h,:,0]/sd
        base = raw@beta+(x["bias"][h,0]-mu@beta)
        delta = x["camera"].ravel()[tr]-base[tr]
        same(len(delta),meta["train"])
        rows = v[tr]
        s,y,t = (x[key].reshape(-1,2)[tr] for key in ("s","y","delayed"))
        small = np.zeros((2,17))
        small[:,:1] = explicit(rows[:,:1],s,delta,.75,.2)
        ref = np.stack([explicit(rows,s,delta,1.,0.),explicit(rows,s,delta,.75,.2),
                        explicit(rows,y,delta,.75,.2),explicit(rows,t,delta,.75,.2),small])
        np.testing.assert_allclose(ref,b["beta"][h],atol=1e-7,rtol=1e-10)
        peak = max(peak,float(abs(ref-b["beta"][h]).max()))
        slope = np.einsum("nd,jkd->njk",v[te],ref)
        amp = b["amplitude"].reshape(-1,5,2)[te]
        amp_err = max(amp_err,float(abs(slope-amp).max()))
        values = base[te,None,None]+slope@signs.T
        model = b["base"].reshape(-1,2)[te,0,None,None]+amp@signs.T
        np.testing.assert_allclose(values,model,atol=1e-7,rtol=1e-10)
        same(sign(values),sign(model))
        pred_err = max(pred_err,float(abs(values-model).max()))
    report = dict(folds=13,models=5,parameters=int(b["beta"].size),coefficient_gap=peak,
                  amplitude_gap_mm=amp_err,margin_gap_mm=pred_err,sign_disagreements=0,
                  margins=int(len(raw)*5*9),history_gap_mm=float(abs(b["base"]-e["held"]).max()),
                  gpu={k:v for k,v in cost.items() if k!="folds"})
    dump(out,report)
    print(report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k,t in (("panel",Path),("pin",str),("run",Path),("fit",str),("out",Path)):
        parser.add_argument(k,type=t)
    validate(**vars(parser.parse_args()))
