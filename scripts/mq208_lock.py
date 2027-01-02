"""Freeze automatic choices and both source models before scoring MQ208.

python -B scripts/mq208_lock.py RUN CAPTURE_PIN MQ180 MQ197 MQ207 OUT [--shared]
No paired routing or use of reference locations or targets during prediction.
"""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from time import monotonic,sleep
import numpy as np
from mq205_lock import (prepare,sign,same,require,receipt,dump,seal,sources,params,cpu,
                        decisions,HEADS,FIT,VECTORS,SCALAR,inputs,cross,ROUTES,TASKS,MODES)
from mq207_fit import code as trained,CROSS,METHODS
from mq207_check import predict
from mq208_capture import code as acquired,recover,records

MODEL = "da5891da2758e71b64c0dfc6f827e4d94f824cbc85498809d321bd605c50fcc9"


def code():
    return acquired()+trained()+[MODEL,FIT,VECTORS,SCALAR]+sources(
        "180_check","181_apply","189_measure","197_identity","198_lock","205_lock",
        "206_check","207_check","208_lock")


def weights(tangent):
    path = tangent/"fit2"
    require(receipt(path,MODEL,trained())["parent"]==CROSS,"camera fit")
    with np.load(path/"fitted.npz",allow_pickle=False) as f:
        w = f["params"]
    require(w.shape==(13,2,153,5) and np.isfinite(w).all(),"weights")
    require(METHODS==("base","derivative","smooth","shift","augment"),"methods")
    return w


def automatic(raw,valid):
    require(raw.shape==(5,2,*valid.shape) and valid.dtype==bool,"source outputs")
    return np.where(valid,sign(raw),0)


def apply(torch,phi,w,h):
    z = torch.cat((phi,torch.ones_like(phi[...,:1])),dim=-1)
    # Index v is the model source group, never a test-time camera input.
    params = torch.as_tensor(w,device=phi.device)[h]
    return torch.einsum("rni,nvic->cvrn",z,params)


def lock(run,pin,old,prior,tangent,out,shared=False):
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
    same(h,np.repeat(np.arange(13),12))
    base,why = inputs(rows)
    x,valid = base["x"],base["good"]
    p = params(old,prior)
    ref = cpu(x,h,p)
    model = weights(tangent)
    expected = predict(model,x,h)
    with torch.inference_mode():
        t = monotonic()
        a,index = (torch.as_tensor(v,device="cuda") for v in (x,h))
        m,s,w,b = (torch.as_tensor(v,device="cuda")[index] for v in p)
        i,j = torch.triu_indices(16,16,device="cuda")
        phi = torch.cat([a,a[...,i]*a[...,j]],dim=-1)
        z = ((phi[:,:,None,:]-m)/s).unsqueeze(-2)
        raw = ((z@w.unsqueeze(-1)).squeeze(-1).squeeze(-1)+b).cpu().numpy()
        scores = apply(torch,phi,model,index).cpu().numpy()
        dt = monotonic()-t
        if shared:
            sleep(4*dt)
    np.testing.assert_allclose(raw,ref,rtol=1e-10,atol=1e-6)
    same(sign(raw),sign(ref))
    np.testing.assert_allclose(scores,expected,rtol=1e-10,atol=1e-6)
    same(sign(scores),sign(expected))
    pred = decisions(raw,valid)
    same(pred[~valid],0)
    out.mkdir()
    dump(out/"config.json",dict(seed=20270102,dtype="float64",shared=shared,free=free,
         device=torch.cuda.get_device_name(),pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],
         python=sys.version,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda))
    np.savez(out/"votes.npz",**base,raw=raw,pred=pred,subject=h,crossed=cross(pred),
             scores=scores,camera=automatic(scores,valid))
    dump(out/"reasons.json",why)
    work = dict(routes=ROUTES,heads=HEADS,views=len(rows),questions=TASKS,modes=MODES,
                candidates=sum(len(row["boxes"])-1 for row in rows),valid=int(base["eligible"].sum()),
                no_valid=int((base["eligible"]==0).sum()),single=int((base["eligible"]==1).sum()),
                multiple=int((base["eligible"]>1).sum()),reasons=[dict(Counter(t)) for t in zip(*why)],
                different=int((base["ids"][0]!=base["ids"][1]).sum()),values=int(raw.size),seconds=dt,
                camera_values=int(scores.size),camera_gap_mm=float(abs(scores-expected).max()),
                methods=METHODS,
                gap_mm=float(abs(ref-raw).max()),complete=valid.sum(1).tolist(),
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(out/"work.json",work)
    print(work)
    seal(out,ver,parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("run","pin","old","prior","tangent","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    lock(**vars(cli.parse_args()))
