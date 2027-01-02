"""Freeze MQ205 single-view selections, held-out decisions and head permutations.

python -B scripts/mq205_lock.py RUN CAPTURE_PIN MQ180 MQ197 OUT [--shared]
Only automatic detections and pose measurements enter the two input routes.
"""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import sys
from time import monotonic,sleep
import numpy as np
from mq33_routing import MAX_PEOPLE,choose
from mq189_measure import points
from mq198_lock import (prepare,sign,same,require,receipt,dump,seal,sources,params,cpu,
                        decisions,HEADS,FIT,VECTORS,SCALAR)
from mq205_capture import code as acquired,recover,records

ROUTES = ("center","largest")
TASKS = ("body","camera")
MODES = ("matched","swapped","body_only","camera_only")


def code():
    return acquired()+[FIT,VECTORS,SCALAR]+sources("180_check","181_apply","189_measure",
                              "197_identity","198_lock","205_lock")


def choose_ids(boxes,count,eligible):
    """Map geometry winners back to one-based detector order. Never return the frame."""
    require(len(boxes)==len(eligible)+1 and len(eligible)==min(count,MAX_PEOPLE)
            and eligible.dtype==bool,"candidate count")
    idx = np.flatnonzero(eligible)+1
    if count>MAX_PEOPLE or not len(idx):
        why = "overflow" if count>MAX_PEOPLE else "no_pose" if count else "no_person"
        return [0,0],[why,why]
    group = [tuple(boxes[0])]+[tuple(boxes[j]) for j in idx]
    info = dict(people=len(idx),objects=[])
    ids,reasons = [],[]
    for policy in ("central","largest"):
        k,why = choose(policy,"",dict(noun=None,cue="plain"),group,info)
        ids.append(int(idx[k-1]) if k is not None else 0)
        reasons.append(why)
    return ids,reasons


def inputs(rows):
    uv = np.zeros((2,len(rows),8,2))
    ok = np.zeros(uv.shape[:-1],bool)
    selected,trace,counts = [],[],[]
    for i,row in enumerate(rows):
        poses = [points(j) for j in row["joints"][1:]]
        if poses:
            xy,mask = map(np.stack,zip(*poses,strict=True))
            eligible = prepare(xy,mask)[1]
        else:
            eligible = np.zeros(0,bool)
        ids,why = choose_ids(row["boxes"],row["info"]["people"],eligible)
        for route,j in enumerate(ids):
            if j:
                uv[route,i],ok[route,i] = poses[j-1]
        selected.append(ids)
        trace.append(why)
        counts.append(int(eligible.sum()))
    x,valid,_,_ = prepare(uv,ok)
    ids = np.array(selected).T
    same(ids>0,valid)
    return dict(uv=uv,joint_ok=ok,ids=ids,x=x,good=valid,eligible=np.array(counts)),trace


def cross(pred):
    """Archive order is camera, body, control. Question order is body, camera."""
    require(pred.ndim==3 and pred.shape[-1]==3 and pred.shape[1]%2==0
            and np.isin(pred,[-1,0,1]).all(),"directions")
    z = pred.reshape(len(pred),-1,2,3)
    return np.stack([z[...,list(order)] for order in ((1,0),(0,1),(1,1),(0,0))],1)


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
    same(h,np.repeat(np.arange(13),20))
    base,why = inputs(rows)
    x,valid = base["x"],base["good"]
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
    np.savez(out/"votes.npz",**base,raw=raw,pred=pred,subject=h,crossed=cross(pred))
    dump(out/"reasons.json",why)
    work = dict(routes=ROUTES,heads=HEADS,views=len(rows),questions=TASKS,modes=MODES,
                candidates=sum(len(row["boxes"])-1 for row in rows),valid=int(base["eligible"].sum()),
                no_valid=int((base["eligible"]==0).sum()),single=int((base["eligible"]==1).sum()),
                multiple=int((base["eligible"]>1).sum()),reasons=[dict(Counter(t)) for t in zip(*why)],
                different=int((base["ids"][0]!=base["ids"][1]).sum()),values=int(raw.size),seconds=dt,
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
