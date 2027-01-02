"""Apply the three frozen MQ198 heads to unique MQ199 counterfactual inputs.

python -B scripts/mq199_apply.py PANEL_DIR MQ180 MQ197 MQ198 OUTPUT [--shared]
Verify against the original decisions and a separate CPU calculation before scoring.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import monotonic, sleep
import numpy as np
from mq180_data import sign
from mq193_fit import table
from mq198_lock import params, cpu, decisions, HEADS, code as locked
from mq199_data import (code as created, J, BLIND, EVAL, prepare, receipt, sources, seal,
                        same, require, dump)

PANEL = "aef7348365d54a2dbb8b5d9e5f44bb49ae36c7f056f435ef64dcefb07572f1c7"


def code():
    return created()+[PANEL]+sources("199_apply")


def read(path):
    require(receipt(path,PANEL,created())["parent"]==EVAL,"panel")
    d = table(path/"panel.npz")
    x,v,_,_ = prepare(d["xy"],d["valid"])
    same(x,d["x"])
    same(v,d["available"])
    same(d["h"],d["src"]//10)
    return d


def device(pts,ok,h,p):
    import torch
    xy,mask,subject = (torch.as_tensor(v,device="cuda") for v in (pts,ok,h))
    origin = xy[:,2:4].mean(dim=1)
    size = torch.linalg.vector_norm(xy[:,:2].mean(dim=1)-origin,dim=1)
    good = mask.all(dim=1)&(size>=1)&torch.isfinite(xy).all(dim=2).all(dim=1)
    x = (xy-origin[:,None])/size.clamp_min(1)[:,None,None]
    x = torch.where(good[:,None,None],x,0.).reshape(len(xy),16)
    i,j = torch.triu_indices(16,16,device="cuda")
    phi = torch.cat([x,x[:,i]*x[:,j]],dim=1)
    m,s,w,b = (torch.as_tensor(v,device="cuda")[subject] for v in p)
    raw = ((phi[:,None]-m)/s*w).sum(dim=-1)+b
    return raw.cpu().numpy(),good.cpu().numpy()


def apply(panel,old,prior,past,out,shared=False):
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
    d = read(panel)
    p = params(old,prior)
    with torch.inference_mode():
        t = monotonic()
        raw,available = device(d["xy"],d["valid"],d["h"],p)
        dt = monotonic()-t
        if shared:
            sleep(4*dt)
    same(available,d["available"])
    check = cpu(d["x"],d["h"],p)
    np.testing.assert_allclose(raw,check,rtol=1e-10,atol=1e-6)
    same(sign(raw),sign(check))
    pred = decisions(raw,available)
    receipt(past/"blind",BLIND,locked())
    a = table(past/"blind/votes.npz")
    np.testing.assert_allclose(raw[:130],a["raw"][J],rtol=1e-10,atol=1e-6)
    same(pred[:130],a["pred"][J])
    same(pred[d["grid"][0]],a["pred"][J,d["grid"][0]])
    same(np.flatnonzero(d["fixed"]!=np.arange(130)),np.flatnonzero(d["choices"][:,0]<0))
    out.mkdir()
    np.savez(out/"pred.npz",values=raw,pred=pred)
    dump(out/"config.json",dict(seed=20270102,dtype="float64",torch=torch.__version__,
            cuda=torch.version.cuda,numpy=np.__version__,python=sys.version,shared=shared,
            pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],free=free,cap_gib=2,
            device=torch.cuda.get_device_name()))
    stats = dict(inputs=len(raw),heads=HEADS,count=int(raw.size),seconds=dt,
                 gap_cpu_mm=float(abs(raw-check).max()),gap_previous_mm=float(abs(raw[:130]-a["raw"][J]).max()),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(out/"work.json",stats)
    print(stats)
    seal(out,v,parent=PANEL)


if __name__=="__main__":
    arg = ArgumentParser(description=__doc__)
    for k in ("panel","old","prior","past","out"):
        arg.add_argument(k,type=Path)
    arg.add_argument("--shared",action="store_true")
    apply(**vars(arg.parse_args()))
