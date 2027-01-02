"""Lock MQ209 automatic pose inputs and both neural readouts before scoring.

python -B scripts/mq209_lock.py MQ198 MQ205 MQ208 MQ180 MQ197 FIT PIN OUT [--shared]
Only the ordered subject for selecting a held-out fold and single-image pose
enter inference. Load no evaluation rows, gold landmarks or action labels.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import monotonic,sleep
import sys
import numpy as np
import mq198_lock as first
import mq205_lock as second
import mq208_lock as third
from mq205_lock import inputs,params,cpu,decisions
from mq209_train import code as trained,network,name,read
from mq209_data import (require,same,sign,values,sources,receipt,table,TRAIN,dump,seal,
                        SEED)

PINS = ("98a92137e0b9aab01600066d3d30e0082edfa75a21a5bfb5aed1031e1b559382",
        "768701f19af53e116ee578a0785ae5700dd3dfe446dceb61653fae1199f54345",
        "ecc275695ca4f05d813dc880e4b98c7af0e042a1ad0efe130fc91c4bf7f2d50a")
PRIOR = (first,second,third)
NAMES = ("geometry","direct","scalar","old","body_only","camera_only","swapped")


def code():
    return trained()+first.code()+second.code()+third.code()+list(PINS)+sources("209_lock")


def ordering(who,clips,hashes):
    same(who,np.concatenate([np.repeat(np.arange(13),n) for n in (5,10,6)]))
    require(len(clips)==len(set(clips))==273 and len(hashes)==len(set(hashes))==546,"overlap")
    order = np.argsort(who,kind="stable")
    ends = (2*order[:,None]+[0,1]).ravel()
    same(np.sort(ends),np.arange(546))
    return order,ends


def prepare_inputs(folders,old,prior):
    items,roster,batch = [],[],[]
    for module,folder,pin,count in zip(PRIOR,folders,PINS,(65,130,78),strict=True):
        parent = receipt(folder/"blind",pin,module.code())["parent"]
        rows = module.recover(folder/"panel",folder/"capture",parent)
        records = module.records(folder/"panel")
        require(len(records)==count and len(rows)==count*2,"roster")
        items.extend(rows)
        roster.extend(records)
        batch.extend([count]*count)
    who = np.array([r["clip"]//30 for r in roster])
    clips = [r["clip"] for r in roster]
    order,ends = ordering(who,clips,[r["sha"] for r in items])
    same([row["sha"] for row in items],[h for r in roster for h in r["hashes"]])
    obs = [items[i] for i in ends]
    a,why = inputs(obs)
    h = who[order].repeat(2)
    raw = cpu(a["x"],h,params(old,prior))
    pred = decisions(raw,a["good"])
    pos = np.argsort(ends)
    for folder,sl in zip(folders[1:],(slice(130,390),slice(390,546)),strict=True):
        v = table(folder/"blind/votes.npz")
        ix = pos[sl]
        for k in ("ids","x","good","uv","joint_ok"):
            same(a[k][:,ix],v[k])
        same(h[ix],v["subject"])
        same(pred[:,ix],v["pred"])
        np.testing.assert_allclose(raw[:,ix],v["raw"],atol=1e-6,rtol=1e-10)
    return dict(**a,who=h,order=order,batch=np.array(batch)[order],old=raw[...,[1,0]]),why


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
                    and meta["step"]==512,"checkpoint")
            for j,key in enumerate(("model","scalar")):
                model.load_state_dict(state[key])
                raw[j,...,sl,:] = model(data).cpu().numpy()
    require(np.isfinite(raw).all(),"predictions")
    return raw[0,...,:30].reshape(*x.shape[:-1],10,3),raw[...,30:]


def routes(q,direct,old,valid):
    require(direct.shape==(2,*valid.shape,2) and old.shape==(*valid.shape,2),"route shape")
    geom = values(q)
    scores = np.stack((geom,direct[0],direct[1],old,geom[...,[0,0]],geom[...,[1,1]],geom[...,::-1]))
    return np.where(valid[...,None],sign(scores),0)


def lock(past,cross,holdout,old,prior,fit,pin,out,shared=False):
    import torch as t
    require(receipt(fit,pin,trained())["parent"]==TRAIN,"model source")
    ver = code()
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and t.cuda.device_count()==1 and t.cuda.is_available(),"one card")
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = False
    free,total = t.cuda.mem_get_info()
    require(free>=4*2**30,"headroom")
    t.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    a,why = prepare_inputs((past,cross,holdout),old,prior)
    start = monotonic()
    q,d = forward(t,fit,a["x"],a["who"],"cuda")
    elapsed = monotonic()-start
    if shared:
        sleep(4*elapsed)
    out.mkdir()
    pred = routes(q,d,a["old"],a["good"])
    np.savez(out/"votes.npz",**a,q=q,direct=d,pred=pred)
    dump(out/"reasons.json",why)
    dump(out/"config.json",dict(pid=os.getpid(),gpu=t.cuda.get_device_name(),
         uuid=os.environ["CUDA_VISIBLE_DEVICES"],tf32=False,shared=shared,
         python=sys.version,torch=str(t.__version__),cuda=t.version.cuda,numpy=np.__version__))
    work = dict(times=273,images=len(a["who"]),selected=a["good"].sum(1).tolist(),
                changed_selection=int((a["ids"][0]!=a["ids"][1]).sum()),
                prior_matched_images=416,methods=NAMES,seconds=elapsed,
                peak_mib=t.cuda.max_memory_allocated()/2**20)
    print(work)
    dump(out/"work.json",work)
    seal(out,ver,parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("past","cross","holdout","old","prior","fit","pin","out"):
        cli.add_argument(arg,type=str if arg=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    lock(**vars(cli.parse_args()))
