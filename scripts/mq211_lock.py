"""Seal MQ211 knee decisions from the two automatic selections of MQ209.

python -B scripts/mq211_lock.py MQ209 TRAIN PIN NEW_DIR [--shared]
No reference landmarks or historical correctness files enter these predictions.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import monotonic,sleep
import sys
import numpy as np
from mq209_train import code as previous,network,name,read
from mq209_lock import forward as original,code as recorded,routes as replay
from mq211_train import code as trained
from mq211_data import (require,same,sign,values,knees,sources,receipt,table,TRAIN,dump,
                        seal,SEED,FROZEN,BLIND)

NAMES = ("transfer","copy","ankle_direct","trained_direct","trained_scalar","trained_geometry")


def code():
    return trained()+recorded()+[BLIND]+sources("211_lock")


def inputs(base):
    require(receipt(base/"train",FROZEN,previous())["parent"]==TRAIN,"ankle weights")
    require(receipt(base/"blind",BLIND,recorded())["parent"]==FROZEN,"ankle predictions")
    a = table(base/"blind/votes.npz")
    same(a["who"],np.repeat(np.arange(13),42))
    same(a["batch"],np.tile([65]*5+[130]*10+[78]*6,13))
    same(replay(a["q"],a["direct"],a["old"],a["good"]),a["pred"])
    return a


def forward(t,path,x,h,device):
    require(x.shape[-2:]==(546,16) and np.isfinite(x).all(),"features")
    same(h,np.repeat(np.arange(13),42))
    raw = np.full((2,*x.shape[:-1],32),np.nan)
    model = network(t).to(device).eval()
    with t.inference_mode():
        for i in range(13):
            sl = slice(42*i,42*i+42)
            data = t.as_tensor(x[...,sl,:],dtype=t.float32,device=device)
            state = read(t,name(path,i,512))
            meta = state["meta"]
            require(meta["held"]==i and meta["seed"]==SEED+i and meta["code"]==trained()
                    and meta["task"]=="knees" and meta["step"]==512,"checkpoint")
            for j,key in enumerate(("model","scalar")):
                model.load_state_dict(state[key])
                raw[j,...,sl,:] = model(data).cpu().numpy()
    require(np.isfinite(raw).all(),"predictions")
    return raw[0,...,:30].reshape(*x.shape[:-1],10,3),raw[...,30:]


def routes(q,d,p,s,valid):
    require(p.shape==q.shape==(*valid.shape,10,3) and
            d.shape==s.shape==(2,*valid.shape,2),"output shapes")
    scores = np.stack((knees(q),values(q),d[0],s[0],s[1],knees(p)))
    return np.where(valid[...,None],sign(scores),0)


def lock(base,fit,pin,out,shared=False):
    import torch as t
    require(receipt(fit,pin,trained())["parent"]==TRAIN,"knee weights")
    ver = code()
    a = inputs(base)
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and t.cuda.device_count()==1 and t.cuda.is_available(),"one card")
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = False
    t.use_deterministic_algorithms(True)
    free,total = t.cuda.mem_get_info()
    require(free>=4*2**30,"reserve")
    t.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    start = monotonic()
    q,d = original(t,base/"train",a["x"],a["who"],"cuda")
    ms = monotonic()-start
    start = monotonic()
    p,s = forward(t,fit,a["x"],a["who"],"cuda")
    elapsed = monotonic()-start
    if shared:
        sleep(4*(ms+elapsed))
    same(q,a["q"])
    same(d,a["direct"])
    pred = routes(q,d,p,s,a["good"])
    same(pred[1:3],a["pred"][:2])
    out.mkdir()
    np.savez(out/"votes.npz",q=q,d=d,p=p,s=s,good=a["good"],batch=a["batch"],pred=pred)
    dump(out/"config.json",dict(pid=os.getpid(),gpu=t.cuda.get_device_name(),
         uuid=os.environ["CUDA_VISIBLE_DEVICES"],tf32=False,shared=shared,
         python=sys.version,torch=str(t.__version__),cuda=t.version.cuda,numpy=np.__version__))
    work = dict(times=273,images=546,selected=a["good"].sum(1).tolist(),original_equal=True,
                methods=NAMES,original_s=ms,specialist_s=elapsed,
                peak_mib=t.cuda.max_memory_allocated()/2**20)
    print(work)
    dump(out/"work.json",work)
    seal(out,ver,parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("base","fit","pin","out"):
        cli.add_argument(arg,type=str if arg=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    lock(**vars(cli.parse_args()))
