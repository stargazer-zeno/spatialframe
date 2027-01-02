"""Apply frozen MQ180 and MQ197 regressors to automatic poses only.

python -B scripts/mq198_lock.py RUN CAPTURE_PIN MQ180 MQ197 OUT [--shared]
Seal paired continuous margins and anatomical votes before location matching.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import monotonic, sleep
import numpy as np
from mq180_check import columns
from mq180_data import prepare, sign, same, require, receipt, dump
from mq181_apply import frozen, FIT
from mq189_capture import seal
from mq189_measure import selected
from mq190_capture import ROUTES
from mq193_fit import sources
from mq197_fit import GEOMETRY
from mq197_identity import code as fitted, NOTE, PIN, digest
from mq198_capture import code as acquired, recover, records

VECTORS = "b5b027949a9d33eb41ddf63b63864cc9023aba63b18fb144fcd5bb7d61870c46"
SCALAR = "4dc0b11c98b9d082c4beb237e0b7d42eec7944a0f28d09503c0694575716dc96"
HEADS = ("C","B","L")


def code():
    return acquired()+[FIT,VECTORS,SCALAR]+sources("180_check","181_apply","189_measure",
                                              "197_identity","198_lock")


def params(old,prior):
    m,s,w,b = frozen(old)
    require(digest(NOTE)==PIN and receipt(prior/"fit",VECTORS,fitted())["parent"]==GEOMETRY,
            "vector training")
    spec = fitted()+[PIN]+sources("197_check","197_identity")
    require(receipt(prior/"identity",SCALAR,spec)["parent"]==VECTORS,"scalar training")
    with np.load(prior/"identity/scalar.npz",allow_pickle=False) as z:
        theta = z["theta"][:,:,1]
    with np.load(prior/"fit/held.npz",allow_pickle=False) as t:
        mu,sd = t["mean"],t["scale"]
    require(theta.shape==(13,153) and mu.shape==sd.shape==(13,152) and (sd>0).all(),"parameters")
    return (np.stack((m,m,mu),1),np.stack((s,s,sd),1),
            np.stack((w[:,:,1,0],w[:,:,2,1],theta[:,:152]),1),
            np.column_stack((b,theta[:,152])))


def cpu(x,h,p):
    require(x.shape[-1]==16 and x.shape[-2]==len(h) and np.issubdtype(h.dtype,np.integer)
            and (h>=0).all() and (h<13).all(),"fold index")
    u = columns(x)
    m,s,w,b = p
    return np.stack([np.sum(((u-m[h,j,:])/s[h,j,:])*w[h,j,:],axis=-1)+b[h,j]
                     for j in range(3)],axis=-1)


def decisions(raw,ok):
    require(raw.shape==ok.shape+(3,) and ok.dtype==bool,"availability")
    return np.where(ok[...,None],sign(raw),0)


def lock(run,pin,old,prior,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and torch.cuda.is_available() and torch.cuda.device_count()==1,"one card")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=4*2**30,"headroom")
    torch.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    ver = code()
    rows = recover(run/"panel",run/"capture",pin)
    h = np.repeat([q["subject"] for q in records(run/"panel")],2)
    same(h,np.repeat(np.arange(13),10))
    uv,ok = map(np.stack,zip(*(selected(rows,k) for k in ROUTES)))
    x,valid,_,_ = prepare(uv,ok)
    p = params(old,prior)
    ref = cpu(x,h,p)
    with torch.inference_mode():
        t = monotonic()
        a,index = (torch.as_tensor(v,device="cuda") for v in (x,h))
        m,s,w,b = (torch.as_tensor(v,device="cuda")[index] for v in p)
        i,j = torch.triu_indices(16,16,device="cuda")
        phi = torch.cat([a,a[...,i]*a[...,j]],dim=-1)
        z = ((phi[:,:,None,:]-m)/s).unsqueeze(-2)
        raw = ((z@w.unsqueeze(-1)).squeeze(-1).squeeze(-1)+b).cpu().numpy()
        dt = monotonic()-t
        if shared:
            sleep(4*dt)
    np.testing.assert_allclose(raw,ref,rtol=1e-10,atol=1e-6)
    same(sign(raw),sign(ref))
    pred = decisions(raw,valid)
    same(pred[~valid],0)
    out.mkdir()
    dump(out/"config.json",dict(seed=20270102,dtype="float64",shared=shared,free=free,
         device=torch.cuda.get_device_name(),pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda))
    np.savez(out/"votes.npz",uv=uv,joint_ok=ok,good=valid,x=x,raw=raw,pred=pred,subject=h)
    work = dict(routes=ROUTES,heads=HEADS,views=len(rows),values=int(raw.size),seconds=dt,
                gap_mm=float(abs(ref-raw).max()),complete=valid.sum(1).tolist(),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(out/"work.json",work)
    print(work)
    seal(out,ver,parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("run","pin","old","prior","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    lock(**vars(cli.parse_args()))
