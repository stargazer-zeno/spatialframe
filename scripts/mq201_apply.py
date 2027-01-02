"""Use paired, confidence-gated coordinates in frozen single-view MQ201 heads.

python -B scripts/mq201_apply.py CAPTURE CAPTURE_PIN MQ180 MQ197 MQ198 NEW_DIR [--shared]
No targets, reference locations or other camera observations enter the substitutions.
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
from mq180_data import prepare, receipt, require, dump, same, digest
from mq189_capture import seal
from mq189_measure import JOINTS
from mq193_fit import sources
from mq198_lock import ROUTES
from mq199_apply import device
from mq201_capture import SIZE, PLAN, PAST, read, code as captured

BLIND = "98a92137e0b9aab01600066d3d30e0082edfa75a21a5bfb5aed1031e1b559382"
J = ROUTES.index("largest")
METHODS = ("original","knees","flip_only","all_pairs","tight_knees")
SWAP = [1,0,3,2,5,4,7,6]


def code():
    return captured()+locked()+[BLIND,digest(PLAN.with_name("clarification.md"))]+sources(
        "199_apply","201_apply")


def mapped(pts,width):
    q = pts.copy()
    q[:,1] = pts[:,1,SWAP]
    q[:,1,:,0] = width-1-q[:,1,:,0]
    return q


def combine(pts,ok,size=SIZE):
    require(pts.shape==(len(pts),3,8,3) and ok.shape==(len(pts),8)
            and np.isfinite(pts).all() and ok.dtype==bool,"observations")
    q = mapped(pts,size[0])
    xy = q[...,:2]
    good = (q[...,2]>=.5)&((xy>=0)&(xy<size)).all(-1)
    same(ok,good[:,0])
    pair = good.reshape(len(pts),3,4,2).all(-1)
    gate = pair&pair[:,:1]
    base = xy[:,0]
    out = np.repeat(base[None],len(METHODS),axis=0)
    for m,k in enumerate([1,1,1,2],1):
        on = np.repeat(gate[:,k],2,axis=1)
        if METHODS[m]!="all_pairs":
            on[:,[0,1,2,3,6,7]] = False
        updated = xy[:,k] if METHODS[m]=="flip_only" else (base+xy[:,k])/2
        out[m] = np.where(on[...,None],updated,base)
    return out,gate,q


def panel(path,pin,past):
    d = read(path,pin)
    require(receipt(past/"blind",BLIND,locked())["parent"]==PAST,"previous lock")
    a = table(past/"blind/votes.npz")
    pts = d["pts"][:,:,JOINTS].copy()
    np.testing.assert_allclose(pts[:,0,:,:2],a["uv"][J],rtol=0,atol=1e-5)
    pts[:,0,:,:2] = a["uv"][J]
    xy,gate,q = combine(pts,a["joint_ok"][J])
    uv = xy.reshape(-1,8,2)
    ok = np.tile(a["joint_ok"][J],(len(METHODS),1))
    h = np.tile(a["subject"],len(METHODS))
    same(h,np.tile(np.repeat(np.arange(13),10),len(METHODS)))
    x,v,_,_ = prepare(uv,ok)
    return dict(xy=uv,valid=ok,h=h,x=x,available=v,gate=gate,measured=q)


def apply(path,pin,old,prior,past,out,shared=False):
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
    d = panel(path,pin,past)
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
    out.mkdir()
    np.savez(out/"pred.npz",values=raw,pred=pred,**d)
    dump(out/"config.json",dict(seed=20270102,dtype="float64",torch=torch.__version__,
            cuda=torch.version.cuda,numpy=np.__version__,python=sys.version,shared=shared,
            pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],free=free,cap_gib=2,
            device=torch.cuda.get_device_name()))
    stats = dict(methods=METHODS,eligible=d["gate"].sum(0).tolist(),
                 complete=available.reshape(-1,130).sum(1).tolist(),inputs=len(raw),heads=HEADS,count=int(raw.size),seconds=dt,
                 gap_cpu_mm=float(abs(raw-check).max()),gap_previous_mm=float(abs(raw[:130]-a["raw"][J]).max()),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(out/"work.json",stats)
    print(stats)
    seal(out,v,parent=pin)


if __name__=="__main__":
    arg = ArgumentParser(description=__doc__)
    for k in ("path","pin","old","prior","past","out"):
        arg.add_argument(k,type=str if k=="pin" else Path)
    arg.add_argument("--shared",action="store_true")
    apply(**vars(arg.parse_args()))
