"""Short MQ212 conditioned paired training. Use a single CUDA device, no evaluation here.

python -B scripts/mq212_train.py MQ81 MQ172 MQ180 MQ209_TRAIN NEW_DIR [--shared] [--resume]
Per-fold checkpoints contain both models, optimizer, loss curves and random
states. The minibatch schedule is regenerated from its seed and verified.
"""
from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from time import monotonic,sleep
import numpy as np
from mq209_train import (BATCH,STEPS,MILESTONES,name,restore,schedule,checkpoint,
                         code as original)
from mq212_data import (training,sources,require,SEED,code as dataset,dump,digest,receipt,
                        seal,TRAIN,FROZEN)


def code():
    return dataset()+sources("212_train")


def network(t):
    nn = t.nn

    class Query(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(16,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
            self.pose = nn.Linear(128,30)
            self.head = nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Linear(64,1))
            self.register_buffer("keys",t.tensor([[-1.,-1.],[-1.,1.],[1.,1.],[1.,-1.]]),
                                 persistent=False)

        def forward(self,x):
            h = self.encoder(x)
            q = self.pose(h)
            features = t.cat((h,q),-1).unsqueeze(-2).expand(*h.shape[:-1],4,158)
            queries = self.keys.expand(*h.shape[:-1],4,2)
            scores = self.head(t.cat((features,queries),-1)).squeeze(-1)
            return t.cat((q,scores),-1)

    return Query()


def pair(t,device,seed):
    t.manual_seed(seed)
    a = network(t).to(device)
    b = deepcopy(a)
    opt = t.optim.AdamW([*a.parameters(),*b.parameters()],lr=.001,weight_decay=.01,
                        foreach=False)
    return a,b,opt


def losses(a,b,y):
    # Checkpoint slots model / scalar denote independent A / F networks here.
    return ((a[:,:30]-y[:,:30]).square().mean(),
            (a[:,30:33]-y[:,30:33]).square().mean(),
            (b[:,:30]-y[:,:30]).square().mean(),
            (b[:,30:]-y[:,30:]).square().mean())


def advance(t,models,x,y,batches):
    a,b,opt = models
    trace = []
    for ix in batches:
        z = x.index_select(0,ix)
        opt.zero_grad(set_to_none=True)
        parts = losses(a(z),b(z),y.index_select(0,ix))
        sum(parts).backward()
        opt.step()
        trace.append(t.stack([v.detach() for v in parts]))
    hist = t.stack(trace).cpu()
    require(bool(t.isfinite(hist).all()),"loss")
    return hist


def read(t,path,meta=None):
    require(digest(path)==path.with_suffix(".hash").read_text().strip(),"checkpoint digest")
    state = t.load(path,weights_only=True,map_location="cpu")
    if meta is not None:
        require(state["meta"]==meta,"training identity")
    n = state["meta"]["step"]
    require(state["losses"].shape==(n,4) and bool(t.isfinite(state["losses"]).all()),"loss history")
    for name in ("model","scalar"):
        require(all(bool(t.isfinite(p).all()) for p in state[name].values()),"weights")
    optim = state["optimizer"]
    require(optim["param_groups"][0]["lr"]==.001 and optim["param_groups"][0]["weight_decay"]==.01,
            "optimizer")
    require(len(optim["state"])==(20 if n else 0),"moments")
    for group in optim["state"].values():
        require(int(group["step"])==n and bool(t.isfinite(group["exp_avg"]).all())
                and bool(t.isfinite(group["exp_avg_sq"]).all()),"optimizer state")
    return state


def fit(t,data,frozen,out,shared):
    ver = code()
    start = monotonic()
    x = t.as_tensor(data["x"].reshape(-1,16),device="cuda",dtype=t.float32)
    y = np.concatenate((data["joints"].reshape(-1,30),data["y"].reshape(-1,4)),axis=-1)
    target = t.as_tensor(y,device="cuda",dtype=t.float32)
    ids = data["ids"].repeat(3)
    folds = []
    for h in range(13):
        tick = monotonic()
        order,key = schedule(t,ids,h)
        order = order.to("cuda")
        models = pair(t,"cuda",SEED+h)
        require(key==json.loads((frozen/"work.json").read_text())["folds"][h]["draw"],"paired schedule")
        losses_cpu = t.empty((0,4))
        base = dict(held=h,seed=SEED+h,draw=key,code=ver,task='queries',batch=BATCH,torch=str(t.__version__),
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
                matched_initializations=13,labels=["A_joints","A_three","F_joints","F_four"],support=data["support"])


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
