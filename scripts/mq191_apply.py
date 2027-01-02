"""Recompute eight counterfactual states with held-person heads, before joining labels.

python -B scripts/mq191_apply.py RUNS INPUT INPUT_PIN NEW_DIR [--shared]
A compares two ankles directly and has two endpoints only.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from mq180_data import sign
from mq186_check import held
from mq189_capture import seal, gpu_setup
from mq189_lock import predict
from mq191_input import (arms, code as inputs, sources, require, same, write,
                         array, receipt, consensus, SENSORS, NAMES)


def code():
    return inputs()+sources("191_apply")


def decisions(z,good):
    require(z.shape[:-1]==(8,*good.shape) and z.shape[-1]==8,"readout axes")
    return sign(z)*good[None,:,:,None]


def invariants(pred,good,bits):
    require(bits.shape==(*pred.shape[:-1],2) and good.shape==pred.shape[1:3],"mask shape")
    same(pred[:,~good],0)
    same(pred[...,:2],np.repeat(pred[:1,...,:2],8,0))
    same(pred[:4,...,6],pred[4:,...,6])
    missing = ~(bits!=0).any(-1)
    same(pred[missing,2:],np.repeat(pred[missing,:1],6,-1))


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
    same(sign(a),sign(b))
    return float(np.abs(a-b).max())


def validate(a,z,b):
    w = consensus(a["raw"])
    same(w,a["stable"])
    bits = arms(w[:,:,0,:2],w[:,:,1,:2])
    pred = decisions(z,a["good"])
    invariants(pred,a["good"],bits)
    table_gap = close(z[:,0],b["table"])
    endpoint_gap = close(z[[0,7],1:].transpose(1,0,2,3),b["margin"])
    same(pred[[0,7],1:].transpose(1,0,2,3),b["pred"][...,:8])
    same(w[1:,:,:,2].transpose(0,2,1),b["pred"][...,8])
    return pred,table_gap,endpoint_gap


def apply(root,folder,pin,out,shared=False):
    version = code()
    receipt(folder,pin,inputs())
    a = array(folder/"sensors.npz")
    w = consensus(a["raw"])
    bits = arms(w[:,:,0,:2],w[:,:,1,:2])
    cover = np.repeat(a["clip"]//30,2)
    same(np.bincount(cover),[120,16])
    params = [held(root,j) for j in range(2)]
    torch,config = gpu_setup()
    z = np.full((*bits.shape[:-1],8),np.nan)
    gaps = []
    start = time.monotonic()
    for j,p in enumerate(params):
        m = cover==j
        x = np.repeat(a["x"][None,:,m,:],8,0)
        scores,difference = predict(torch,x,bits[:,:,m,:],p,"cuda")
        z[:,:,m,:] = scores
        gaps.append(difference)
    dt = time.monotonic()-start
    if shared:
        time.sleep(4*dt)
    pred,ref_gap,auto_gap = validate(a,z,array(folder/"anchors.npz"))
    out.mkdir()
    summary = dict(routes=SENSORS,heads=NAMES[:-1],margins=z.size,gpu_cpu=gaps,ref_gap=ref_gap,
                   auto_gap=auto_gap,sign_disagreements=0,elapsed=dt,folds=[0,1],
                   endpoint_missing=(pred[[0,7]]==0).sum(2).tolist(),
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"config.json",dict(**config,shared=shared))
    write(out/"summary.json",summary)
    np.savez(out/"blind.npz",pred=pred,margin=z,ankle=w[:,:,:,2])
    print("margins",z.size,"gaps",gaps,ref_gap,auto_gap,"seconds",dt)
    seal(out,version,parent=pin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","folder","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    p.add_argument("--shared",action="store_true")
    apply(**vars(p.parse_args()))
