"""Short MQ211 paired knee training. Use a single CUDA device, no evaluation here.

python -B scripts/mq211_train.py MQ81 MQ172 MQ180 MQ209_TRAIN NEW_DIR [--shared] [--resume]
Per-fold checkpoints contain both models, optimizer, loss curves and random
states. The minibatch schedule is regenerated from its seed and verified.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from time import monotonic,sleep
import numpy as np
from mq209_train import (BATCH,STEPS,MILESTONES,name,read,pair,restore,schedule,checkpoint,
                         advance,code as original)
from mq211_data import (training,sources,require,SEED,code as dataset,dump,digest,receipt,
                        seal,TRAIN,FROZEN)


def code():
    return dataset()+sources("211_train")


def initial(t,models,path,h,key):
    base = read(t,name(path,h,0))
    m = base["meta"]
    require(m["code"]==original() and m["draw"]==key and m["step"]==0 and
            m["held"]==h and m["seed"]==SEED+h,"fold comparison")
    for kind,model in zip(("model","scalar"),models[:2],strict=True):
        require(all(t.equal(v.cpu(),base[kind][k]) for k,v in model.state_dict().items()),
                "paired initialization")


def fit(t,data,frozen,out,shared):
    ver = code()
    start = monotonic()
    x = t.as_tensor(data["x"].reshape(-1,16),device="cuda",dtype=t.float32)
    y = np.concatenate((data["joints"].reshape(-1,30),data["y"].reshape(-1,2)),axis=-1)
    target = t.as_tensor(y,device="cuda",dtype=t.float32)
    ids = data["ids"].repeat(3)
    folds = []
    for h in range(13):
        tick = monotonic()
        order,key = schedule(t,ids,h)
        order = order.to("cuda")
        models = pair(t,"cuda",SEED+h)
        initial(t,models,frozen,h,key)
        losses_cpu = t.empty((0,3))
        base = dict(held=h,seed=SEED+h,draw=key,code=ver,task='knees',batch=BATCH,torch=str(t.__version__),
                    cuda=t.version.cuda,dtype="float32")
        complete = [name(out,h,n).with_suffix(".hash").is_file() for n in MILESTONES]
        require(complete==sorted(complete,reverse=True),"checkpoint chain")
        prev = None
        for step,exists in zip(MILESTONES,complete,strict=True):
            path = name(out,h,step)
            meta = dict(**base,step=step,previous=prev)
            if not exists:
                if step:
                    new = advance(t,models,x,target,order[step-256:step])
                    losses_cpu = t.cat((losses_cpu,new))
                checkpoint(t,path,meta,models,losses_cpu)
            # Exercise the real restoration path before proceeding to the next block.
            state = read(t,path,meta)
            if step==0:
                require(all(t.equal(v,state["scalar"][k]) for k,v in state["model"].items()),
                        "initialization")
            else:
                require(t.equal(state["losses"][:step-256],losses_cpu[:step-256]),"prefix")
            losses_cpu = restore(t,models,state)
            prev = digest(path)
        dt = monotonic()-tick
        folds.append(dict(held=h,draw=key,rows=int((ids!=h).sum()),first32=losses_cpu[:32].mean(0).tolist(),
                          last32=losses_cpu[-32:].mean(0).tolist(),seconds=dt))
        print("fold",h,"seconds",round(dt,3),"last",folds[-1]["last32"],flush=True)
        require(t.cuda.mem_get_info()[0]>=4*2**30,"headroom")
        if shared:
            sleep(4*dt)
    return dict(folds=folds,steps=STEPS,batch=BATCH,seed=SEED,seconds=monotonic()-start,
                peak_mib=t.cuda.max_memory_allocated()/2**20,checkpoints=39,
                matched_initializations=13,labels=["joints","knee_direct","knee_only"],support=data["support"])


def train(knee,torso,old,frozen,out,shared=False,resume=False):
    import torch as t
    ver = code()
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and t.cuda.is_available() and t.cuda.device_count()==1,"one card")
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32 = False
    t.use_deterministic_algorithms(True)
    free,total = t.cuda.mem_get_info()
    require(free>8*2**30,"budget")
    t.cuda.set_per_process_memory_fraction(4*2**30/total,0)
    require(receipt(frozen,FROZEN,original())['parent']==TRAIN,'ankle training identity')
    data = training(knee,torso,old)
    if resume:
        require(out.is_dir() and not (out/"seal.json").exists() and
                json.loads((out/"config.json").read_text())["code"]==ver,"unfinished run")
    else:
        out.mkdir()
    cfg = dict(code=ver,pid=os.getpid(),gpu=t.cuda.get_device_name(),free=free,
               uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,tf32=False,deterministic=True,
               python=sys.version,torch=str(t.__version__),cuda=t.version.cuda,numpy=np.__version__,
               seed=SEED,steps=STEPS,batch=BATCH,cap_gib=4,schedule="constant")
    dump(out/(f"resume-{os.getpid()}.json" if resume else "config.json"),cfg)
    work = fit(t,data,frozen,out,shared)
    dump(out/"work.json",work)
    print({k:v for k,v in work.items() if k!="folds"})
    seal(out,ver,parent=TRAIN)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("knee","torso","old","frozen","out"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--shared",action="store_true")
    cli.add_argument("--resume",action="store_true")
    train(**vars(cli.parse_args()))
