"""Post-hoc algebraic check of D against the implied scalar ridge model.

python -B scripts/mq197_identity.py MQ180 FIT PIN NEW_DIR [--shared]
Fit exactly the two coefficients in the identity note. Only export aggregate discrepancies.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import time
import numpy as np
from mq180_data import require, same, sign, digest, dump
from mq180_stats import selections
from mq193_fit import seal, sources
from mq193_loss import basis, design
from mq197_check import checked_inputs, code

NOTE = Path(__file__).resolve().parents[1]/"reports/mq197_vector/identity.md"
PIN = "bbaa43ffa7033ace018dac8d140b00ece98c528be482ff6e82f56856e6995fe3"
LAM = .001
RATIO = 3./5.


def compare(d,a,raw,baseline,diagonal):
    require(raw.shape==baseline.shape+(2,) and diagonal.shape==baseline.shape and
            np.isfinite(raw).all(),"arrays")
    diff = abs(raw[:,:,0]-baseline)
    require(diff.max()<=1e-6,"scalar reference")
    same(sign(raw[:,:,0]),sign(baseline))
    error = raw[:,:,1]-diagonal/RATIO
    signs = sign(raw[:,:,1])
    other = sign(diagonal)
    y = sign(d["targets"][:,:,0])
    counts = {}
    for k,pair,m in selections(d,a):
        if k in ("LR_reverse","LR_same","all"):
            b = y[m][:,pair]
            old,new = other[m][:,pair],signs[m][:,pair]
            h,j = (old==b).all(1),(new==b).all(1)
            counts[k] = dict(n=len(b),D=int(h.sum()),scalar=int(j.sum()),changed=int((h!=j).sum()),
                             differing_pairs=int((old!=new).any(1).sum()))
    return dict(base_max_mm=float(diff.max()),views=int(error.size),
                max_mm=float(abs(error).max()),rmse_mm=float(np.sqrt(np.mean(error*error))),
                sign_mismatches=int((signs!=other).sum()),scopes=counts)


def run(old,fit,pin,out,shared=False):
    import torch
    require(digest(NOTE)==PIN,"analysis note")
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and torch.cuda.is_available() and torch.cuda.device_count()==1,"one card")
    torch.manual_seed(20270102)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=16*2**30,"headroom")
    torch.cuda.set_per_process_memory_fraction(8*2**30/total,0)
    d,a,_,f,_ = checked_inputs(old,fit,pin)
    ids = d["subject"]
    regs = [LAM,LAM*RATIO]
    raw = np.empty((len(ids),3,2))
    w = []
    out.mkdir()
    dump(out/"config.json",dict(note=PIN,seed=20270102,dtype="float64",reg=regs,
             torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,numpy=np.__version__,
             pid=os.getpid(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared))
    t0 = time.monotonic()
    def tensor(x):
        return torch.as_tensor(x,device="cuda",dtype=torch.float64)
    with torch.inference_mode():
        phi = basis(torch,tensor(d["features"]))
        for h in range(13):
            start = time.monotonic()
            tr,te = np.flatnonzero(ids!=h),np.flatnonzero(ids==h)
            same(len(set(ids[tr])),12)
            m,s = (tensor(f[k][h]) for k in ("mean","scale"))
            x = design(torch,phi[tr],m,s).flatten(0,1)
            y = tensor(d["targets"][tr,:,0]).reshape(-1)
            system = x.T@x/len(y)
            rhs = x.T@y/len(y)
            params = []
            for lam in regs:
                matrix = system.clone()
                matrix.diagonal()[:-1] += lam
                params.append(torch.linalg.solve(matrix,rhs))
            theta = torch.stack(params,1)
            raw[te] = (design(torch,phi[te],m,s)@theta).cpu().numpy()
            w.append(theta.cpu().numpy())
            require(torch.cuda.mem_get_info()[0]>=4*2**30,"memory")
            if shared:
                time.sleep(4*(time.monotonic()-start))
    dt = time.monotonic()-t0
    np.savez(out/"scalar.npz",pred=raw,theta=np.stack(w))
    detail = compare(d,a,raw,-f["pred"][:,:,0,2],-f["pred"][:,:,2,2])
    detail.update(seconds=dt,peak_mib=torch.cuda.max_memory_allocated()/2**20,reg=regs)
    dump(out/"identity.json",detail)
    print(detail)
    seal(out,code()+[PIN]+sources("197_check","197_identity"),pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("old","fit","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    cli.add_argument("--shared",action="store_true")
    run(**vars(cli.parse_args()))
