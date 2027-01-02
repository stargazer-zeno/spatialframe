"""Enumerate single-axis alternatives, check on CPU and lock six risk signals.

python -B scripts/mq202_lock.py MQ201 MQ180 MQ197 NEW_DIR [--shared]
Consumes only automatic inputs and frozen regressors. No evaluation labels.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import sys
from time import monotonic, sleep
import numpy as np
from mq180_data import dump
from mq189_capture import seal
from mq198_lock import params
from mq202_axes import (native,grid,quadratic,ranked,controls,sources,code as axes,
                        same,require,sign,AXES,METHODS,VOTES,LENGTHS)

BATCH = 8192


def code():
    return axes()+sources("202_lock")


def forward(d,g,p,shared):
    import torch
    left,right = torch.triu_indices(16,16,device="cuda")
    x,h = (torch.as_tensor(d[k],device="cuda") for k in ("x","h"))
    mu,s,w,b = (torch.as_tensor(v[:,1],device="cuda") for v in p)
    work = []
    i,j,t = (torch.as_tensor(g[k],device="cuda") for k in ("i","j","u"))
    for start in range(0,len(i),BATCH):
        tick = monotonic()
        sl = slice(start,start+BATCH)
        a = x[i[sl]]
        a[torch.arange(len(a),device="cuda"),8+j[sl]] = t[sl]
        idx = h[i[sl]]
        phi = torch.cat((a,a[:,left]*a[:,right]),dim=1)
        z = (((phi-mu[idx])/s[idx])*w[idx]).sum(1)+b[idx]
        work.append(z.cpu().numpy())
        if shared:
            sleep(4*(monotonic()-tick))
    return np.concatenate(work)


def lock(latest,old,prior,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"GPU visibility")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>4*2**30,"capacity")
    torch.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    v = code()
    d = native(latest)
    p = params(old,prior)
    t = monotonic()
    g = grid(d)
    grid_time = monotonic()-t
    with torch.inference_mode():
        t = monotonic()
        z = forward(d,g,p,shared)
        gpu_time = monotonic()-t
    t = monotonic()
    check = quadratic(d,g,p)
    same(sign(z),sign(check))
    np.testing.assert_allclose(z,check,rtol=1e-10,atol=1e-6)
    shift = controls(latest,d)
    r = ranked(d,g,z,shift)
    alt = ranked(d,g,check,shift)
    for k in r:
        np.testing.assert_array_equal(r[k],alt[k])
    cpu_time = monotonic()-t
    answered = d["pred"]!=0
    require((r["counts"][answered]>0).all() and not r["counts"][~answered].any(),"coverage")
    out.mkdir()
    np.savez(out/"grid.npz",**g,z=z)
    np.savez(out/"risk.npz",**r)
    dump(out/"config.json",dict(seed=20270102,dtype="float64",torch=torch.__version__,
            cuda=torch.version.cuda,numpy=np.__version__,python=sys.version,shared=shared,
            pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],free=free,cap_gib=2,
            device=torch.cuda.get_device_name()))
    info = dict(axes=AXES,methods=METHODS,views=len(answered),answered=int(answered.sum()),
                theoretical=int(answered.sum()*LENGTHS.sum()),inside=int(z.size),
                inside_axes=r["counts"].sum(0).tolist(),reversed_axes=r["flipped"].sum(0).tolist(),
                no_flip=int((answered&np.isposinf(r["loss"])).sum()),
                tied=int((r["ties"]>1).sum()),batch=BATCH,grid_seconds=grid_time,
                gpu_seconds=gpu_time,check_seconds=cpu_time,gap_mm=float(abs(z-check).max()),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(out/"work.json",info)
    print(info)
    seal(out,v,parent=VOTES)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("latest","old","prior","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--shared",action="store_true")
    lock(**vars(p.parse_args()))
