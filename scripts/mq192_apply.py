"""Replay frozen single-view parameters on six line observations and fixed supports.

python -B scripts/mq192_apply.py RUNS MQ191 MEASURE PIN NEW_DIR [--shared]
Outputs per-view margins and ternary decisions without accessing evaluation labels.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from mq180_data import sign
from mq186_check import held
from mq189_capture import gpu_setup
from mq189_lock import predict, NAMES
from mq191_apply import close, code as previous
from mq192_geometry import stable, variants, CONTROLS, LINE, METHODS
from mq192_measure import (SENSORS, code as measured, same, require, array, sources, seal,
                           receipt, OBS, write)

PRIOR = "c3a726fe34d221abe4b7e57e97e0d124478be23a0a7377377a5897b6ce47bbbd"


def code():
    return measured()+previous()+[PRIOR]+sources("192_apply")


def design(s):
    same(stable(s["raw"]),s["stable"])
    v = variants(s["stable"])
    require(v.shape==(22,5,136,2),"support indices")
    for i,k in enumerate(CONTROLS):
        m,n = v[6+2*i:8+2*i]
        same(m!=0,n!=0)
        same(m,np.where(v[LINE]!=0,v[k],0))
        same(n,np.where(v[k]!=0,v[LINE],0))
    same(v[16:]!=0,np.repeat((v[:6]!=0).all(0)[None],6,0))
    return v


def classify(z,good,bits):
    require(z.shape[:-1]==bits.shape[:-1] and z.shape[-1]==8 and
            good.shape==bits.shape[1:3] and good.dtype==bool,"axes")
    p = sign(z)*good[None,:,:,None]
    same(p[:,~good],0)
    same(p[...,:2],np.repeat(p[:1,...,:2],len(z),axis=0))
    missing = (bits==0).all(-1)
    same(p[missing,2:],np.repeat(p[missing,:1],6,axis=-1))
    same(p[6:16:2,...,6],p[7:16:2,...,6])
    same(p[16:,...,6],np.repeat(p[16:17,...,6],6,axis=0))
    return p


def anchors(prior,z,p):
    require(receipt(prior/"blind",PRIOR,previous())["parent"]==OBS,"source")
    ref = array(prior/"blind/blind.npz")
    same(p[:2],ref["pred"][[0,7]])
    return close(z[:2],ref["margin"][[0,7]])


def apply(root,prior,folder,pin,out,shared=False):
    version = code()
    require(receipt(folder,pin,measured())["parent"]==OBS,"inputs")
    a = array(folder/"observations.npz")
    bits = design(a)
    cover = np.repeat(a["clip"]//30,2)
    same(np.bincount(cover),[120,16])
    params = [held(root,j) for j in range(2)]
    torch,config = gpu_setup()
    z = np.full((*bits.shape[:-1],8),np.nan)
    gaps = []
    start = time.monotonic()
    for j,p in enumerate(params):
        m = cover==j
        x = np.repeat(a["x"][None,:,m,:],len(bits),0)
        scores,difference = predict(torch,x,bits[:,:,m,:],p,"cuda")
        z[:,:,m,:] = scores
        gaps.append(difference)
    dt = time.monotonic()-start
    if shared:
        time.sleep(4*dt)
    pred = classify(z,a["good"],bits)
    anchor_gap = anchors(prior,z,pred)
    out.mkdir()
    summary = dict(routes=SENSORS,heads=NAMES[:-1],margins=z.size,gpu_cpu=gaps,anchor_gap=anchor_gap,
                   methods=METHODS,sign_disagreements=0,elapsed=dt,folds=[0,1],
                   endpoint_missing=(pred[:6]==0).sum(2).tolist(),
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"config.json",dict(**config,shared=shared))
    write(out/"summary.json",summary)
    np.savez(out/"blind.npz",pred=pred,margin=z,bits=bits)
    print("margins",z.size,"gaps",gaps,anchor_gap,"seconds",dt)
    seal(out,version,parent=pin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","prior","folder","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    p.add_argument("--shared",action="store_true")
    apply(**vars(p.parse_args()))
