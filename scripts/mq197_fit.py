"""Fit four vector single-view regressions leaving out one entire person at a time.

python -B scripts/mq197_fit.py MQ180_PANEL GEOMETRY NEW_DIR [--shared]
Input is the sealed training array. Save margins and parameters before reading groups.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import time

import numpy as np
from mq180_data import require, digest, dump, same
from mq180_fit import local_shift, SEED, code as previous
from mq193_loss import basis, standardized, design
from mq193_fit import sources, PANEL, seal, panel_data
from mq197_loss import METHODS, REG, TOL, fitted
from mq193_fit import table, receipt
from mq197_data import code as prepared

GEOMETRY = "e6891b2609c6d3356547819cf5fe337e2f31343babc55eadf0959ef10857e540"


def code():
    return previous()+prepared()+[GEOMETRY]+sources("193_loss","197_loss","197_fit")


def vectors(folder,d):
    require(receipt(folder,GEOMETRY,prepared())["parent"]==PANEL,"source vectors")
    z = table(folder/"geometry.npz")
    same(z["subject"],d["subject"])
    require(z["back"].shape==(13,3,3,3) and z["y"].shape==(81097,3,3),"dimensions")
    np.testing.assert_allclose(-z["y"][:,:,2],d["targets"][:,:,0],atol=1e-6,rtol=0)
    return z


def fold(torch,phi,ids,d,z,h):
    tr,mis = local_shift(ids,d["complete"],d["shift"],h)
    te = np.flatnonzero(ids==h)
    require(len(np.unique(ids[tr]))==12 and len(te)>0 and len(tr)+len(te)==len(ids),"held person")
    require((np.diff(np.sort(mis,axis=1),axis=1)>0).all(),"time control")
    def tensor(a):
        return torch.as_tensor(a,device=phi.device)
    train = phi[tensor(tr)]
    m,sd = standardized(torch,train)
    x = design(torch,train,m,sd)
    people,counts = np.unique(ids[tr],return_counts=True)
    same(np.repeat(people,counts),ids[tr])
    y = tensor(z["y"][tr])
    back = tensor(z["back"][people])
    require(y.dtype==back.dtype==torch.float64,"precision")
    w,logs = fitted(torch,x,y,back,tuple(counts.tolist()),tensor(mis).long())
    raw = (design(torch,phi[tensor(te)],m,sd)@w.reshape(153,-1)).reshape(len(te),3,len(METHODS),3)
    require(torch.isfinite(raw).all().item(),"vectors")
    return te,raw.cpu().numpy(),[q.cpu().numpy() for q in (m,sd,w)],logs,len(tr)


def fit(panel,geometry,out,shared=False):
    import torch
    v = code()
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and torch.cuda.is_available() and torch.cuda.device_count()==1,"one GPU")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=16*2**30,"headroom")
    torch.cuda.set_per_process_memory_fraction(8*2**30/total,0)
    d = panel_data(panel)
    ids = d["subject"]
    z = vectors(geometry,d)
    pred = np.full((len(ids),3,len(METHODS),3),np.nan)
    rows,par = [],[]
    out.mkdir()
    dump(out/"config.json",dict(cpu_threads=1,seed=SEED,dtype="float64",methods=METHODS,reg=REG,
        tolerance=TOL,shared=shared,free=free,cap_gib=8,
        device=torch.cuda.get_device_name(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],pid=os.getpid(),
        python=sys.version,cuda=torch.version.cuda,torch=torch.__version__,numpy=np.__version__))
    start = time.monotonic()
    with torch.inference_mode():
        x = torch.as_tensor(d["features"],device="cuda")
        require(x.dtype==torch.float64,"precision")
        phi = basis(torch,x)
        for h in range(13):
            tick = time.monotonic()
            te,raw,params,logs,n = fold(torch,phi,ids,d,z,h)
            pred[te] = raw
            par.append(params)
            dt = time.monotonic()-tick
            rows.append(dict(held=h,train=n,test=len(te),seconds=dt,solutions=logs))
            print("held",h,n,len(te),
                  "grad",max(t["grad_inf"] for t in logs.values()),"seconds",round(dt,3),flush=True)
            require(torch.cuda.mem_get_info()[0]>=4*2**30,"remaining memory")
            if shared:
                time.sleep(4*dt)
    same(np.isfinite(pred),True)
    m,sd,theta = map(np.stack,zip(*par,strict=True))
    stats = dict(seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20,folds=rows)
    np.savez(out/"held.npz",mean=m,scale=sd,theta=theta,pred=pred)
    dump(out/"work.json",stats)
    print("fit",stats["seconds"],stats["peak_mib"])
    seal(out,v,GEOMETRY)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel",type=Path)
    parser.add_argument("geometry",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--shared",action="store_true")
    fit(**vars(parser.parse_args()))
