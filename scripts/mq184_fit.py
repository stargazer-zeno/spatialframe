"""Fit five camera residual predictors by leave-one-subject-out expected risk.

python -B scripts/mq184_fit.py PANEL PIN NEW_RUN [--shared]
Reads a sealed geometry design, never the held-out predictions or scoring groups.
"""
import argparse
from pathlib import Path
import os
import sys
import time
import numpy as np
from mq184_data import digest, dump, read, receipt, require, versions

METHODS = ("D","R","Y","T","F")
A,P,REG = .75,.20,.001


def code():
    return versions()+[digest(Path(__file__))]


def solve(torch,v,s,r,a,p):
    """Average the squared loss, including diagonal variance of corrupted bits."""
    n,d = v.shape
    require(n>0 and s.shape==(n,2) and r.shape==(n,) and 0<=a<=1 and 0<=p<=1,"training inputs")
    mu = (a*(1-2*p))*s
    nu = a*s.square()
    def moment(w):
        return (v.T@(v*w[:,None]))/n
    left,right = (moment(w) for w in nu.T)
    cross = moment(mu[:,0]*mu[:,1])
    gram = torch.cat((torch.cat((left,cross),1),torch.cat((cross.T,right),1)),0)
    rhs = (mu.T@(r[:,None]*v)).flatten()/n
    return torch.linalg.solve(gram+REG*torch.eye(2*d,device=v.device,dtype=v.dtype),rhs).reshape(2,d)


def calibrate(torch,d,device,shared):
    def tensor(k):
        return torch.as_tensor(d[k],device=device,dtype=torch.float64)
    x = tensor("x").reshape(-1,16)
    ids = np.repeat(d["subject"],3)
    i,j = torch.triu_indices(16,16,device=device)
    phi = torch.cat((x,x[:,i]*x[:,j]),1)
    main,y,late = [tensor(k).reshape(-1,2) for k in ("s","y","delayed")]
    c = tensor("camera").flatten()
    mean,scale,weights,bias = (tensor(k) for k in ("mean","scale","weights","bias"))
    estimate = np.full((len(ids),2),np.nan)
    effect = np.full((len(ids),len(METHODS),2),np.nan)
    folds,bank = [],[]
    for h in range(13):
        tick = time.monotonic()
        train,test = np.flatnonzero(ids!=h),np.flatnonzero(ids==h)
        require(len(np.unique(ids[train]))==12 and len(test)>0,"subject split")
        tr,te = [torch.as_tensor(t,device=device) for t in (train,test)]
        # Training rows must use this fold's own frozen base, not other folds' predictions.
        norm = (phi-mean[h])/scale[h]
        pred = norm@weights[h]+bias[h]
        v = torch.cat((torch.ones_like(norm[:,:1]),norm[:,:16]),1)
        rows,target = v[tr],c[tr]-pred[tr,0]
        s = main[tr]
        full = solve(torch,rows,s,target,A,P)
        small = torch.zeros_like(full)
        small[:,:1] = solve(torch,rows[:,:1],s,target,A,P)
        beta = torch.stack((solve(torch,rows,s,target,1.,0.),full,
                            solve(torch,rows,y[tr],target,A,P),
                            solve(torch,rows,late[tr],target,A,P),small))
        null = solve(torch,rows,s,target,A,.5)
        require(torch.count_nonzero(null).item()==0,"fair-coin coefficient")
        estimate[test] = pred[te].cpu().numpy()
        effect[test] = (v[te]@beta.flatten(0,1).T).reshape(-1,len(METHODS),2).cpu().numpy()
        bank.append(beta.cpu().numpy())
        elapsed = time.monotonic()-tick
        folds.append(dict(held=h,train=len(train),test=len(test),seconds=elapsed))
        print("fold",h,len(train),len(test),round(elapsed,4),flush=True)
        if shared:
            time.sleep(max(.05,elapsed*4))
    ans = dict(beta=np.stack(bank),base=estimate.reshape(-1,3,2),
               amplitude=effect.reshape(-1,3,len(METHODS),2))
    require(all(np.isfinite(v).all() for v in ans.values()),"nonfinite coefficients")
    return ans,folds


def main(panel,pin,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"one GPU")
    receipt(panel,pin,versions())
    d = read(panel/"train.npz")
    require(d["x"].shape==(81097,3,16) and d["camera"].shape==(81097,3),"layout")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=12*2**30,"reserve")
    torch.cuda.set_per_process_memory_fraction(6*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(device=torch.cuda.get_device_name(),host=os.uname().nodename,
         pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,free=free,cap_gib=6,
         seed=20270102,dtype="float64",torch=torch.__version__,methods=METHODS,keep=A,flip=P,ridge=REG,
         python=sys.version,cuda=torch.version.cuda,numpy=np.__version__))
    start = time.monotonic()
    with torch.inference_mode():
        raw,folds = calibrate(torch,d,"cuda",shared)
    elapsed = time.monotonic()-start
    np.savez(out/"learned.npz",**raw)
    stats = dict(seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20,folds=folds)
    dump(out/"work.json",stats)
    dump(out/"seal.json",dict(parent=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("elapsed",elapsed,"peak",stats["peak_mib"])
    print("fit",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--shared",action="store_true")
    main(**vars(p.parse_args()))
