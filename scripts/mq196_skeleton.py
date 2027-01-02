"""Decompose camera and body sign errors on held-person MQ180 predictions.

python -B scripts/mq196_skeleton.py MQ180 NEW_JSON
Use only the original training-side projections and sealed held-out estimates.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq180_check import load
from mq180_data import require, sign, dump, same
from mq193_fit import BASE
from mq196_views import code


def tally(y,p):
    require(y.shape==p.shape and y.shape==(len(y),2) and len(y)>0 and np.isfinite(p).all()
            and np.isfinite(y).all() and (sign(y)!=0).all(),"inputs")
    labels = sign(y)
    done = sign(p)==labels
    camera,body = done.T
    counts = [int(x.sum()) for x in (camera&body,~camera&body,camera&~body,~camera&~body)]
    same(sum(counts),len(y))
    return dict(n=len(y),both=counts[0],camera_wrong_only=counts[1],body_wrong_only=counts[2],
                neither=counts[3],camera_correct=int(camera.sum()),body_correct=int(body.sum()),
                predicted_same=int((sign(p[:,0])==sign(p[:,1])).sum()),
                no_sign=int((sign(p)==0).any(1).sum()))


def evaluate(root,out):
    code()
    d,a,f = load(root/"panel",root/"fit",BASE)
    y,p = d["targets"],f["pred"][:,:,2,:]
    ok = a["valid"]&d["good"]
    require(ok.shape==(81097,3) and ok.all() and p.shape==y.shape==ok.shape+(2,),"scope")
    same_sign = sign(y[...,0])==sign(y[...,1])
    strong = (abs(y)>=100).all(-1)
    rows = {}
    for name,scope in (("all",ok),("strong",ok&strong)):
        counts = {}
        for key,m in (("pooled",scope),("same",scope&same_sign),("opposite",scope&~same_sign)):
            counts[key] = tally(y[m],p[m])
            print(name,key,counts[key])
        for k,x in counts["pooled"].items():
            same(counts["same"][k]+counts["opposite"][k],x)
        rows[name] = counts
    dump(out,dict(source=BASE,threshold_mm=100,rows=rows))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("root","out"):
        p.add_argument(k,type=Path)
    evaluate(**vars(p.parse_args()))
