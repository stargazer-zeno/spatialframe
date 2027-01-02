"""Seal MQ213 switch and direct decisions from the two automatic selections of MQ209.

python -B scripts/mq213_lock.py MQ209 MQ212 TRAIN PIN NEW_DIR [--shared]
No reference landmarks or historical correctness files enter these predictions.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import monotonic,sleep
import sys
import numpy as np
from mq211_lock import inputs
from mq212_lock import code as previous
from mq213_train import code as trained,read,name,network
from mq213_data import (require,same,sign,targets,sources,receipt,table,TRAIN,dump,
                        seal,SEED,JOINT)

NAMES = ("switch","copy","direct","specialist","scalar","conditioned","geometry")


def code():
    return trained()+previous()+sources("213_lock")


def prior(base,joint):
    a = inputs(base)
    receipt(joint/"blind",JOINT,previous())
    b = table(joint/"blind/votes.npz")
    for key in ("batch","good"):
        same(a[key],b[key])
    same(a["pred"][0],b["pred"][7,...,:2])
    return a,b["pred"]


def forward(t,path,x,h,device):
    require(x.shape[-2:]==(546,16) and np.isfinite(x).all(),"features")
    same(h,np.repeat(np.arange(13),42))
    raw = np.full((2,*x.shape[:-1],2),np.nan)
    model = network(t).to(device).eval()
    with t.inference_mode():
        for i in range(13):
            sl = slice(42*i,42*i+42)
            data = t.as_tensor(x[...,sl,:],dtype=t.float32,device=device)
            state = read(t,name(path,i,512))
            meta = state["meta"]
            require(meta["held"]==i and meta["seed"]==SEED+i and meta["code"]==trained()
                    and meta["task"]=="switch" and meta["step"]==512,"checkpoint")
            for j,key in enumerate(("model","scalar")):
                model.load_state_dict(state[key])
                raw[j,...,sl,:] = model(data).cpu().numpy()
    require(np.isfinite(raw).all(),"predictions")
    return raw


def routes(logits,ankle,old,valid):
    require(logits.shape==(2,*valid.shape,2) and ankle.shape==(*valid.shape,2)
            and old.shape==(10,*valid.shape,4),"output layout")
    same(old[7,...,:2],ankle)
    flip = np.where(logits[0]>0,-ankle,ankle)
    direct = np.where(logits[1]>0,1,-1)
    scores = [flip,ankle,direct]+[old[i][...,[3,2]]
                                   for i in (8,9,5,4)]
    answers = np.stack([np.concatenate((ankle,k[...,::-1]),axis=-1) for k in scores])
    return np.where(valid[...,None],answers,0).astype(np.int8)


def lock(base,joint,fit,pin,out,shared=False):
    import torch as t
    require(receipt(fit,pin,trained())["parent"]==TRAIN,"switch weights")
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
    s = forward(t,fit,a["x"],a["who"],"cuda")
    elapsed = monotonic()-start
    if shared:
        sleep(4*elapsed)
    pred = routes(s,a["pred"][0],b,a["good"])
    same(pred[1,...,:2],a["pred"][0])
    out.mkdir()
    np.savez(out/"votes.npz",s=s,good=a["good"],batch=a["batch"],pred=pred)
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
