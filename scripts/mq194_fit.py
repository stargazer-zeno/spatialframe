"""Fit six single-view regressions leaving out one entire person at a time.

python -B scripts/mq194_fit.py MQ180_PANEL NEW_DIR [--shared]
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
from mq194_loss import METHODS, REG, TOL, arrange, solve

PLAN = Path(__file__).resolve().parents[1]/"reports/mq194_shape/protocol.md"
PIN = "4a8d1653c4b69c24854e521ebf4d3fed822d6115b05a510d7fb828a8705c1797"


def code():
    require(digest(PLAN)==PIN,"plan")
    return previous()+[PANEL,PIN]+sources("193_loss","193_fit","194_loss","194_fit")


def fold(torch,phi,ids,d,h):
    tr,mis = local_shift(ids,d["complete"],d["shift"],h)
    te = np.flatnonzero(ids==h)
    require(len(np.unique(ids[tr]))==12 and len(te)>0 and len(tr)+len(te)==len(ids),"held person")
    require((np.diff(np.sort(mis,axis=1),axis=1)>0).all(),"time control")
    def tensor(a):
        return torch.as_tensor(a,device=phi.device)
    train = phi[tensor(tr)]
    m,sd = standardized(torch,train)
    x = design(torch,train,m,sd)
    y = tensor(d["targets"][tr,:,0])
    require(y.dtype==torch.float64 and (y.abs()>1e-7).all().item(),"millimetre labels")
    shifted = arrange(torch,x,y,tensor(mis).long())
    params = []
    logs = {}
    for name in METHODS:
        a,b = shifted if name=="T" else (x,y)
        theta,logs[name] = solve(torch,a,b,name)
        params.append(theta)
    w = torch.stack(params,1)
    raw = design(torch,phi[tensor(te)],m,sd)@w
    require(torch.isfinite(raw).all().item(),"margins")
    return te,raw.cpu().numpy(),[q.cpu().numpy() for q in (m,sd,w)],logs,len(tr)


def fit(panel,out,shared=False):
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
    pred = np.full((len(ids),3,len(METHODS)),np.nan)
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
            te,raw,params,logs,n = fold(torch,phi,ids,d,h)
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
    seal(out,v,PANEL)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--shared",action="store_true")
    fit(**vars(parser.parse_args()))
