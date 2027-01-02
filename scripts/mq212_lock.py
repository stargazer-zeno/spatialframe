"""Seal MQ212 four-query decisions from the two automatic selections of MQ209.

python -B scripts/mq211_lock.py MQ209 MQ211 TRAIN PIN NEW_DIR [--shared]
No reference landmarks or historical correctness files enter these predictions.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import monotonic,sleep
import sys
import numpy as np
from mq211_lock import inputs,code as previous
from mq212_train import code as trained,read,name,network
from mq212_data import (require,same,sign,targets,sources,receipt,table,TRAIN,dump,
                        seal,SEED,JOINT)

NAMES = ("geometry","direct","copy","add","full_geometry","full_direct",
         "old_transfer","old_copy","specialist","scalar")


def code():
    return trained()+previous()+sources("212_lock")


def prior(base,joint):
    a = inputs(base)
    receipt(joint/"blind",JOINT,previous())
    b = table(joint/"blind/votes.npz")
    for key in ("batch","good","q"):
        same(a[key],b[key])
    same(a["pred"][0],b["pred"][1])
    return a,b["pred"]


def forward(t,path,x,h,device):
    require(x.shape[-2:]==(546,16) and np.isfinite(x).all(),"features")
    same(h,np.repeat(np.arange(13),42))
    raw = np.full((2,*x.shape[:-1],34),np.nan)
    model = network(t).to(device).eval()
    with t.inference_mode():
        for i in range(13):
            sl = slice(42*i,42*i+42)
            data = t.as_tensor(x[...,sl,:],dtype=t.float32,device=device)
            state = read(t,name(path,i,512))
            meta = state["meta"]
            require(meta["held"]==i and meta["seed"]==SEED+i and meta["code"]==trained()
                    and meta["task"]=="queries" and meta["step"]==512,"checkpoint")
            for j,key in enumerate(("model","scalar")):
                model.load_state_dict(state[key])
                raw[j,...,sl,:] = model(data).cpu().numpy()
    require(np.isfinite(raw).all(),"predictions")
    return raw[...,:30].reshape(2,*x.shape[:-1],10,3),raw[...,30:]


def routes(q,d,ankle,knee,valid):
    require(q.shape==(2,*valid.shape,10,3) and d.shape==(2,*valid.shape,4)
            and ankle.shape==(*valid.shape,2) and knee.shape==(6,*valid.shape,2),"outputs")
    copy = d[0].copy()
    copy[...,3] = copy[...,0]
    add = copy.copy()
    add[...,3] += add[...,2]-add[...,1]
    scores = [targets(q[0]),d[0],copy,add,targets(q[1]),d[1]]
    scores.extend(np.concatenate((ankle,knee[i,...,::-1]),axis=-1) for i in (0,1,3,4))
    return np.where(valid[...,None],sign(np.stack(scores)),0)


def lock(base,joint,fit,pin,out,shared=False):
    import torch as t
    require(receipt(fit,pin,trained())["parent"]==TRAIN,"query weights")
    ver = code()
    a,b = prior(base,joint)
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and t.cuda.device_count()==1 and t.cuda.is_available(),"one card")
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = False
    t.use_deterministic_algorithms(True)
    free,total = t.cuda.mem_get_info()
    require(free>=4*2**30,"reserve")
    t.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    start = monotonic()
    p,s = forward(t,fit,a["x"],a["who"],"cuda")
    elapsed = monotonic()-start
    if shared:
        sleep(4*elapsed)
    pred = routes(p,s,a["pred"][0],b,a["good"])
    same(pred[7,...,:2],a["pred"][0])
    out.mkdir()
    np.savez(out/"votes.npz",p=p,s=s,good=a["good"],batch=a["batch"],pred=pred)
    dump(out/"config.json",dict(pid=os.getpid(),gpu=t.cuda.get_device_name(),
         uuid=os.environ["CUDA_VISIBLE_DEVICES"],tf32=False,shared=shared,
         python=sys.version,torch=str(t.__version__),cuda=t.version.cuda,numpy=np.__version__))
    work = dict(times=273,images=546,selected=a["good"].sum(1).tolist(),original_equal=True,
                methods=NAMES,both_models_s=elapsed,
                peak_mib=t.cuda.max_memory_allocated()/2**20)
    print(work)
    dump(out/"work.json",work)
    seal(out,ver,parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("base","joint","fit","pin","out"):
        cli.add_argument(arg,type=str if arg=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    lock(**vars(cli.parse_args()))
