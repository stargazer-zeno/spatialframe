"""Fit MQ82 on 84 source examples and seal five deployment schedules before scoring.

python -B scripts/mq82_fit.py INPUTS NEW
No transfer keys, noun names, reference masks or targets are used by predict().
"""
import argparse
from pathlib import Path

import numpy as np
import mq82_model as model
import mq82_prepare as prep
from mq8_data import digest,dump
from mq61_score import array
from mq77_inputs import MODELS,seal
from mq77_policy import require,sign

INPUTS = "d7ef75c1db0c7e5c57e22324250aa0ef1dedd980260830eaac94ab891e428d84"
SCHEDULES = ("hash","00","01","10","11")
POLICIES = (*model.NAMES,"O","P","A")


def prompts(d):
    i,j = d["start"].T
    n = len(i)
    x = np.arange(n)[:,None]
    a = np.column_stack([i,np.tile([0,0,1,1],(n,1))])
    b = np.column_stack([j,np.tile([0,1,0,1],(n,1))])
    return x,a,b


def fit(data):
    x,a,b = prompts(data)
    weights = {}
    info = {}
    for k in model.NAMES:
        f = model.features(data["a"][x,a[:,1:]],data["d"][x,b[:,1:]],data["p"][:,None],k)
        loss,change = model.objective(f,data["y"],data["h"],k)
        w,mix,record = model.optimize(loss,change,5 if k=="R" else 0)
        weights[k] = w
        weights[k+"_mix"] = mix
        info[k] = dict(**record,weights=w.tolist())
    return weights, info


def predict(d,weights):
    x,a,b = prompts(d)
    m = d["a"][x,a]
    direct = d["d"][x,b]
    p = np.broadcast_to(d["p"][:,None],m.shape)
    base = sign(d["a"].mean(1))
    require(np.isin(base,[-1,1]).all(), "A unresolved")
    first = np.where(sign(m),sign(m),1)
    fallback = first*p
    paths = dict(A=np.stack([np.broadcast_to(base[:,None],p.shape),p],-1),
                 P=np.stack([first,p],-1))
    raw = {}
    for k in model.NAMES:
        f = model.features(m,direct,p,k)
        q = model.joint(weights[k],f)
        paths[k] = model.decode(q,fallback,p)
        raw[k+"_q"] = q
    q = raw["R_q"]
    independent = model.product(q)
    raw["O_q"] = independent
    for l,r in [(0,3),(1,2)]:
        np.testing.assert_allclose(q[...,l]-q[...,r],independent[...,l]-independent[...,r],
                                   atol=1e-12,rtol=0)
    fixed = paths["R"].prod(-1)
    np.testing.assert_array_equal(model.decode(independent,fallback,p,fixed=fixed),paths["R"])
    paths["O"] = model.decode(independent,fallback,p)
    require((paths["F"][...,1]==p).all(), "F fixed pose")
    tokens = d["ta"][x,a]+d["td"][x,b]
    logical,extra = d["extra"]
    summary = dict(logical=int(logical+2*len(p)), pose=len(d["fallback"]),
                   tokens=(extra+tokens.sum(0)).tolist(), A_tokens=int(extra+d["ta"].sum()),
                   first_ties=(sign(m)==0).sum(0).tolist())
    return dict(**raw,**paths), summary


def run(folder,out):
    meta = seal(folder,INPUTS)
    require(meta["plan"]==digest(prep.PROTOCOL)==prep.PLAN and
            digest(Path(prep.__file__))==meta["reader"],"reader or protocol")
    out.mkdir()
    stats = {}
    for k in MODELS:
        weights, check = fit(array(folder/f"{k}_source.npz"))
        result,cost = predict(array(folder/f"{k}_transfer.npz"),weights)
        np.savez(out/f"{k}_model.npz",**weights)
        np.savez(out/f"{k}_pred.npz",**result)
        stats[k] = dict(losses=check,cost=cost)
        print(k,{name:(row["solver_status"],row["bound"]) for name,row in check.items()})
        print(cost)
    dump(out/"fit.json",stats)
    prep.file_seal(out,inputs=INPUTS,fit=digest(Path(__file__)),model=digest(Path(model.__file__)))
    print(digest(out/"seal.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("out",type=Path)
    run(**vars(cli.parse_args()))
