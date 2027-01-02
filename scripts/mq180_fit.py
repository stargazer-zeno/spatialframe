"""Fit five single-view readouts under leave-one-person-out supervision on CUDA.

python -B scripts/mq180_fit.py PANEL PIN NEW_RUN [--shared]
Produces raw held-out margins and coefficients only. No evaluation groups are read.
"""
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from mq180_data import digest, dump, require, receipt, versions

MODELS = ("Lin","Q","B","Shift","Both")
RIDGE = .001
SEED = 20270102


def code():
    return versions()+[digest(Path(__file__))]


def local_shift(ids,complete,table,held):
    """Index a training subset only. A different identity may never enter the variance term."""
    mask = (ids!=held)&complete
    indices = np.flatnonzero(mask)
    require(len(indices)>0 and len(table)==len(ids)==len(complete),"split")
    inverse = np.full(len(ids),-1,int)
    inverse[indices] = np.arange(len(indices))
    shuffled = inverse[table[indices]]
    require((shuffled>=0).all() and np.array_equal(ids[table[indices]],np.tile(ids[indices,None],(1,3))),
            "cross-person shift")
    for order in shuffled.T:
        require(np.array_equal(np.sort(order),np.arange(len(indices))),"shift coverage")
    return indices,shuffled


def solve(torch,train,y,test,mis):
    """Moments are scaled per training prediction. Regression outputs are millimetres."""
    mean = train.mean((0,1))
    sd = train.std((0,1),unbiased=False)
    sd = torch.where(sd<1e-8,1.,sd)
    x = (train-mean)/sd
    ymean = y.mean((0,1))
    target = (y-ymean).flatten(0,1)
    rows = x.flatten(0,1)
    n,p = rows.shape
    gram = rows.T@rows/n + RIDGE*torch.eye(p,dtype=x.dtype,device=x.device)
    cross = rows.T@target/n

    def penalty(group):
        a = (group-group.mean(1,keepdim=True)).flatten(0,1)
        return a.T@a/n

    q = torch.linalg.solve(gram,cross)
    lin = torch.zeros_like(q)
    lin[:16] = torch.linalg.solve(gram[:16,:16],cross[:16])
    both = torch.linalg.solve(gram+penalty(x),cross)
    b = torch.stack((q[:,0],both[:,1]),dim=1)
    wrong = x[mis,torch.arange(3,device=x.device)]
    misplaced = torch.linalg.solve(gram+penalty(wrong),cross[:,1])
    shift = torch.stack((q[:,0],misplaced),dim=1)
    weights = torch.stack([lin,q,b,shift,both],dim=1)
    pred = ((test-mean)/sd)@weights.flatten(1)
    pred = pred.reshape(*test.shape[:-1],len(MODELS),2)+ymean
    return pred,(weights,mean,sd,ymean)


def fit(torch,d,dev,shared):
    start = time.monotonic()
    x = torch.as_tensor(d["features"],device=dev)
    y = torch.as_tensor(d["targets"],device=dev)
    require(x.shape==(81097,3,16) and y.shape==(81097,3,2) and x.dtype==y.dtype==torch.float64,
            "shape or dtype")
    i,j = torch.triu_indices(16,16,device=dev)
    design = torch.cat((x,x[...,i]*x[...,j]),dim=-1)
    ids = d["subject"]
    pred = np.full((*x.shape[:2],len(MODELS),2),np.nan)
    params,folds = [],[]
    for held in range(13):
        tick = time.monotonic()
        idx,mis = local_shift(ids,d["complete"],d["shift"],held)
        left = np.flatnonzero(ids==held)
        require(len(set(ids[idx]))==12 and len(left)>0 and np.all(ids[idx]!=held),"subject split")
        train = torch.as_tensor(idx,device=dev)
        test = torch.as_tensor(left,device=dev)
        result,par = solve(torch,design[train],y[train],design[test],torch.as_tensor(mis,device=dev))
        pred[left] = result.cpu().numpy()
        params.append(tuple(z.cpu().numpy() for z in par))
        elapsed = time.monotonic()-tick
        folds.append(dict(held=held,train_times=len(idx),test_times=len(left),seconds=elapsed))
        print("fold",held,"train",len(idx),"held",len(left),"seconds",round(elapsed,3),flush=True)
        if dev=="cuda":
            require(torch.cuda.mem_get_info()[0]>4096*2**20,"memory reserve")
        if shared:
            time.sleep(max(.1,elapsed*4))
    require(np.isfinite(pred).all(),"nonfinite predictions")
    pred[~d["good"]] = 0.
    data = dict(zip(("weights","mean","scale","offset"),map(np.stack,zip(*params,strict=True)),strict=True))
    return dict(pred=pred,**data),folds,time.monotonic()-start


def main(panel,pin,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"single card")
    receipt(panel,pin,versions())
    with np.load(panel/"fit.npz",allow_pickle=False) as f:
        d = dict(f)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=16*2**30,"free memory")
    torch.cuda.set_per_process_memory_fraction(8*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(device=torch.cuda.get_device_name(),host=os.uname().nodename,
         pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,free=free,cap_gib=8,
         models=MODELS,seed=SEED,ridge=RIDGE,variance_weight=1.,dtype="float64",torch=torch.__version__,
         python=sys.version,cuda=torch.version.cuda,numpy=np.__version__))
    with torch.inference_mode():
        data,folds,elapsed = fit(torch,d,"cuda",shared)
    np.savez(out/"held.npz",**data)
    stats = dict(folds=folds,fit_seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump(out/"work.json",stats)
    dump(out/"seal.json",dict(parent=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("fit",elapsed,stats["peak_mib"])
    print("fit seal",digest(out/"seal.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel",type=Path)
    cli.add_argument("pin")
    cli.add_argument("out",type=Path)
    cli.add_argument("--shared",action="store_true")
    main(**vars(cli.parse_args()))
