"""Enumerate the four single-view ankle configurations in MQ182.

python -B scripts/mq182_worlds.py PANEL PIN NEW_RUN [--shared]
The only model input is sealed camera geometry. Save margins and local signs.
"""
import argparse
from pathlib import Path
import os
import sys
import time
import numpy as np
from mq182_data import digest, dump, read, receipt, require, versions

EPS = 1e-7


def code():
    return versions()+[digest(Path(__file__))]


def enumerate_views(torch,x):
    """Reflect each ankle through the orthogonal foot of the knee on its ray."""
    a,k = x[...,:2,:],x[...,6:8,:]
    u = torch.nn.functional.normalize(a,dim=-1)
    second = 2*(k*u).sum(-1,keepdim=True)*u-a
    z = torch.stack((a[...,2],second[...,2]),dim=-2)
    choice = torch.tensor([[0,0],[1,0],[0,1],[1,1]],device=x.device,dtype=torch.bool)
    world = torch.where(choice[...,None],second.unsqueeze(-3),a.unsqueeze(-3))
    usable = (second[...,2]>0)&((second[...,2]-a[...,2]).abs()>EPS)
    kept = (~choice|usable.unsqueeze(-2)).all(-1)
    delta = world[...,1,:]-world[...,0,:]
    front = torch.linalg.cross(x[...,3,:]-x[...,2,:],x[...,5,:]-x[...,4,:])
    front = torch.nn.functional.normalize(front,dim=-1)
    body = (delta*front.unsqueeze(-2)).sum(-1)
    camera = -delta[...,2]
    local = world[...,2]-k[...,2].unsqueeze(-2)
    return dict(roots=z,valid=kept,margins=torch.stack((camera,body),-1),local=local)


def main(panel,pin,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"one GPU")
    receipt(panel,pin,versions())
    x = read(panel/"geometry.npz")["xyz"]
    require(x.shape==(81097,2,8,3) and x.dtype==np.float64,"camera layout")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=4*2**30,"reserve")
    torch.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(device=torch.cuda.get_device_name(),host=os.uname().nodename,
         pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,free=free,cap_gib=2,
         seed=20270102,dtype="float64",torch=torch.__version__,epsilon=EPS,batch=16384,
         python=sys.version,cuda=torch.version.cuda,numpy=np.__version__))
    start = time.monotonic()
    batches = []
    with torch.inference_mode():
        for i in range(0,len(x),16384):
            t = time.monotonic()
            batch = enumerate_views(torch,torch.as_tensor(x[i:i+16384],device="cuda"))
            batches.append({k:v.cpu().numpy() for k,v in batch.items()})
            if shared:
                time.sleep(max(.05,(time.monotonic()-t)*4))
    elapsed = time.monotonic()-start
    raw = {k:np.concatenate([b[k] for b in batches]) for k in batches[0]}
    require(raw["valid"][...,0].all() and all(np.isfinite(v).all() for v in raw.values()),"worlds")
    np.savez(out/"trace.npz",**raw)
    stats = dict(seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20,batches=len(batches))
    dump(out/"work.json",stats)
    dump(out/"seal.json",dict(parent=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats)
    print("worlds",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--shared",action="store_true")
    main(**vars(p.parse_args()))
