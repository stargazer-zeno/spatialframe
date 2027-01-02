"""Apply held-person heads to each automatic route and seal predictions without targets.

python -B scripts/mq190_lock.py RUNS MEASURE PIN NEW_DIR [--shared]
Inputs are single-view automatic features and same-view local signs for two window sizes.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from mq186_check import held
from mq188_data import array, receipt, require, write, sources, same, PILOT
from mq189_capture import seal, gpu_setup
from mq189_lock import predict, decisions, NAMES, WEIGHTS
from mq190_measure import code as measured, ROUTES, SIZES


def code():
    return measured()+[WEIGHTS]+sources("181_check","185_apply","185_check","186_check",
                                       "189_lock","190_lock")


def sensors(data):
    same(data["clip"],np.repeat(PILOT,SIZES))
    x = np.repeat(data["x"][:,None],2,axis=1)
    good = np.repeat(data["good"][:,None],2,axis=1)
    s = data["stable"].transpose(0,2,1,3)
    require(x.shape==(4,2,136,16) and good.shape==x.shape[:-1] and good.dtype==bool
            and s.shape==(4,2,136,4) and np.isin(s,[-1,0,1]).all(),"sensor layout")
    return x,good,s[...,:2],s[...,2],data["clip"]//30


def check(pred,ok,bits):
    same(pred[:,0,:,:2],pred[:,1,:,:2])
    same(pred[~ok,:8],0)
    missing = (bits==0).all(-1)
    same(pred[missing,2:8],np.repeat(pred[missing,0:1],6,axis=-1))
    require(np.isin(pred,[-1,0,1]).all(),"signs")


def lock(root,measure,pin,out,shared=False):
    version = code()
    receipt(measure,pin,measured())
    x,ok,bits,a,fold = sensors(array(measure/"observations.npz"))
    same(np.bincount(fold),[120,16])
    params = [held(root,i) for i in range(2)]
    torch,config = gpu_setup()
    start = time.monotonic()
    z = np.full((*ok.shape,8),np.nan)
    gaps = []
    for i,p in enumerate(params):
        m = fold==i
        v,gap = predict(torch,x[:,:,m,:],bits[:,:,m,:],p,"cuda")
        z[:,:,m,:] = v
        gaps.append(gap)
    elapsed = time.monotonic()-start
    if shared:
        time.sleep(4*elapsed)
    pred = decisions(z,ok,a)
    check(pred,ok,bits)
    out.mkdir()
    np.savez(out/"blind.npz",margin=z,pred=pred)
    work = dict(routes=ROUTES,heads=NAMES,folds=[0,1],windows=[22,11],margins=z.size,
                maximum_errors=gaps,sign_disagreements=0,seconds=elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"config.json",dict(**config,shared=shared))
    write(out/"summary.json",work)
    print(work)
    seal(out,version,parent=pin)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","measure","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    lock(**vars(cli.parse_args()))
