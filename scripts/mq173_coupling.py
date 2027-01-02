"""Decompose fixed MQ173 comparisons by the two predicted handedness signs.

python -B scripts/mq173_coupling.py RUN BLIND_PIN NEW_JSON [--score SCORE_PIN]
Before scoring, count votes. Afterwards, stratify only the existing hit masks.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest,dump
from mq77_inputs import seal,load
from mq77_policy import require
from mq150_data import same,array
from mq173_readout import frozen
from mq173_geometry import METHODS
from mq173_roster import PROTOCOL

NOTE="d03ab71453c8352730fd96a3cf6e2c1e1c81e83636782440bf8ec259b587768a"
PAIRS=(("image","camera"),("old2d","old"),("body","image"))
STRATA=((-1,"negative"),(1,"positive"),(0,"unavailable"))


def partition(x,g,hits=None):
    t=x["tools"]
    h,p=x["h"],x["pol"]
    require(g.shape==h.shape==p.shape and np.isin(g,[-1,0,1]).all(),"image signs")
    for first,second in PAIRS[:2]:
        i,j=METHODS.index(first),METHODS.index(second)
        same(t[:,i],t[:,j]*g)
        c=x["screen"][:,:,j]
        stable=np.where(c[:,0]==c[:,1],c[:,0],0)
        same(t[:,i],stable*(h*g)*p)
    r={}
    for s,name in STRATA:
        use=h*g==s
        a=dict(n=int(sum(use)),groups=len(set(x["group"][use])))
        for first,second in PAIRS:
            i,j=METHODS.index(first),METHODS.index(second)
            both=use & (t[:,i]!=0) & (t[:,j]!=0)
            change=both & (t[:,i]!=t[:,j])
            pair=dict(common=int(sum(both)),opposite=int(sum(change)))
            if hits is not None:
                same(hits[change,i],~hits[change,j])
                pair.update(joint_gain=int(sum(hits[change,i,0])),joint_loss=int(sum(hits[change,j,0])))
            a[first+"_vs_"+second]=pair
        r[name]=a
    require(sum(v["n"] for v in r.values())==len(h),"partition")
    return r


def check(root,pin,score,out):
    require(digest(PROTOCOL.with_name("coupling.md"))==NOTE,"note")
    x=frozen(root/"blind",pin)
    obs=load(root/"blind/trace.json")
    g=np.array([[r["image"] for r in row] for row in obs])
    same(g[:,0],g[:,1])
    y=None
    if score:
        require(seal(root/"scored",score)["blind"]==pin,"scores")
        y=array(root/"scored/hits.npz")["hit"]
    report=partition(x,g[:,0],y)
    if score:
        main=load(root/"scored/results.json")["sections"]["all"]["contrasts"]
        for a,b in PAIRS:
            k=a+"_vs_"+b
            for field in ("common","opposite","joint_gain","joint_loss"):
                same(main[k][field],sum(r[k][field] for r in report.values()))
    dump(out,report)
    print({k:r["n"] for k,r in report.items()},digest(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--score")
    check(**vars(p.parse_args()))
