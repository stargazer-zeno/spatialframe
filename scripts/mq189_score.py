"""Score the sealed 16-view batch and compare against the MQ188 archive.

python -B scripts/mq189_score.py PRIOR CACHE CAPTURE MEASURE BLIND BLIND_PIN NEW_DIR
Only aggregate results leave the private run directory.
"""
import argparse
from pathlib import Path

import numpy as np
from mq188_score import code as previous, receipt, same, require, sources, array, write
from mq189_capture import recover, seal, ROUTES
from mq189_measure import code as measured, SENSORS
from mq189_lock import NAMES, code as locked
from mq189_stats import (PARTS, assignment, people, location, depth_stats, cross)

PREVIOUS = "28fdbda30684de959d5277a28042a46826e913d41cf5fa96d58ebae168b26bfa"


def code():
    return locked()+[PREVIOUS]+sources("189_stats","189_score")


def load(prior,cache,capture,measure,blind,pin):
    r = receipt(blind,pin,locked())
    m = receipt(measure,r["parent"],measured())
    rows,_ = recover(cache,capture,m["capture"])
    a = array(measure/"observations.npz")
    b = array(blind/"blind.npz")
    receipt(prior/"scored",PREVIOUS,previous())
    s = array(prior/"scored/decisions.npz")
    ix = s["person"]==1
    same(s["rows"][ix],a["rows"])
    require(ix.sum()==8 and not (s["same"][ix]|s["reverse"][ix]).any(),"scope")
    same(a["stable"][0],s["stable"][ix.repeat(2)])
    same(a["signs"][0],s["signs"][ix.repeat(2)])
    old = s["pred"][ix].reshape(16,-1)
    same(b["pred"][0,0],np.column_stack((old[:,0],s["body"][ix].ravel(),old[:,1:8])))
    np.testing.assert_allclose(b["margin"][0,0],s["margin"][ix.repeat(2)],atol=1e-8,rtol=0)
    target = np.repeat(s["c"][ix].reshape(-1,1),len(NAMES),axis=1)
    target[:,1] = s["b"][ix].ravel()
    same(abs(target),1)
    return rows,a,b["pred"],target,s["truth"][ix.repeat(2)]


def score(prior,cache,capture,measure,blind,pin,out):
    rows,a,pred,target,truth = load(prior,cache,capture,measure,blind,pin)
    matches = [assignment(r,xy) for r,xy in zip(rows,a["uv"][0],strict=True)]
    masks = dict(all=np.ones(16,bool),left=np.arange(16)%2==0,right=np.arange(16)%2==1)
    for flag in (True,False):
        masks["outside" if flag else "inside"] = np.array([m["outside"] is flag for m in matches])
    positioning,local,accuracy = {},{},{}
    for k,name in enumerate(SENSORS):
        if k:
            positioning[name] = {key:location(a,k,mask) for key,mask in masks.items()}
        local[name] = {radius:{key:depth_stats(a,k,mask,w,truth) for key,mask in masks.items()}
                       for w,radius in enumerate(("main","half"))}
    for k,name in enumerate(ROUTES,1):
        accuracy[name] = {radius:cross(pred[:,w],target,k)
                          for w,radius in enumerate(("main","half"))}
    result = dict(people=people(rows,matches),location=positioning,parts=PARTS,
                  methods=NAMES,depth=local,crossed=accuracy,images=16,times=8,
                  subjects=1,reverse=0,same=0,training=True)
    out.mkdir()
    write(out/"results.json",result)
    write(out/"assignment.json",matches)
    np.savez(out/"targets.npz",target=target,truth=truth)
    print(result["people"])
    for name in ROUTES:
        for cell,counts in accuracy[name]["main"]["counts"].items():
            print(name,cell,"single",counts["single"],"both",counts["both"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior","cache","capture","measure","blind","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(p.parse_args()))
