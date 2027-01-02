"""Fit three single-view classifiers leaving out one entire person at a time.

python -B scripts/mq193_fit.py MQ180_PANEL NEW_DIR [--shared]
Input is the sealed training array. Save margins and parameters before reading groups.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import time

import numpy as np
from mq180_data import versions, require, sign, digest, dump, same, receipt
from mq180_fit import local_shift, SEED, code as previous
from mq193_loss import (basis, standardized, design, pair, solve,
                        REG, ARMIJO, TOL, SLACK, LIMIT, CUTS)

PLAN = Path(__file__).resolve().parents[1]/"reports/mq193_joint/protocol.md"
PIN = "93fdd1b4781a50b885294c5c6fcec1a34bba8b5175483ae047d054c0c8d166e0"
PANEL = "b69833662eb8d31cbe63789c099ca2e0fb2c82a43732c9f1c02f5c6b80c43907"
BASE = "4afaf406a20594460bae87074adb80361143efb86baaf47fb7b1b66522595f40"
METHODS = ("I","J","T")


def sources(*names):
    return [digest(Path(__file__).with_name("mq"+k+".py")) for k in names]


def code():
    require(digest(PLAN)==PIN,"plan")
    return previous()+[PANEL,PIN]+sources("193_loss","193_fit")


def table(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def seal(out,v,parent):
    files = {p.name:digest(p) for p in sorted(out.iterdir())}
    dump(out/"seal.json",dict(parent=parent,code=v,files=files))
    print("seal",digest(out/"seal.json"))


def panel_data(panel):
    receipt(panel,PANEL,versions())
    d = table(panel/"fit.npz")
    require(d["features"].shape==(81097,3,16) and d["targets"].shape==(81097,3,2)
            and np.isfinite(d["features"]).all() and d["good"].all() and d["complete"].all(),
            "training inputs")
    same(np.unique(d["subject"]),np.arange(13))
    return d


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
    y = tensor(sign(d["targets"][tr,:,0]).astype(np.float64))
    a,b = pair(torch,x,y,tensor(mis))
    params = []
    logs = {}
    for name,v in zip(METHODS,(a,a,b),strict=True):
        theta,hist = solve(torch,v,name!="I")
        logs[name] = hist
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
    pred = np.full((len(ids),3,3),np.nan)
    rows,par = [],[]
    out.mkdir()
    dump(out/"config.json",dict(cpu_threads=1,seed=SEED,dtype="float64",methods=METHODS,reg=REG,
        tolerance=TOL,limit=LIMIT,cuts=CUTS,armijo=ARMIJO,slack=SLACK,shared=shared,free=free,cap_gib=8,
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
            rows.append(dict(held=h,train=n,test=len(te),seconds=dt,steps=logs))
            print("held",h,n,len(te),"updates",[len(t)-1 for t in logs.values()],
                  "grad",max(t[-1]["grad_inf"] for t in logs.values()),"seconds",round(dt,3),flush=True)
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
