"""Batch medians and signed depth differences for the locked MQ183 windows.

python -B scripts/mq183_measure.py PANEL PIN NEW_RUN [--shared]
Only pixels and lengths are read. Save per-view continuous measurements and signs.
"""
import argparse
from pathlib import Path
import os
import sys
import time
import numpy as np
from mq183_data import digest, dump, read, receipt, require, versions

EPS = 1e-12


def code():
    return versions()+[digest(Path(__file__))]


def medians(torch,pixels,n):
    """Even sample counts require the mean of the two middle values."""
    require(pixels.ndim==2 and pixels.dtype==torch.float32 and n.shape==(len(pixels),)
            and ((n>0)&(n<=pixels.shape[1])).all().item(),"padded windows")
    selected = torch.arange(pixels.shape[1],device=pixels.device)[None]<n[:,None]
    values = torch.where(selected,pixels,torch.inf).sort(1).values
    i = torch.stack(((n-1)//2,n//2),1)
    mid = values.gather(1,i)
    z = (mid[:,0]+mid[:,1])*.5
    return z.masked_fill((torch.isnan(pixels)&selected).any(1),torch.nan).double()


def compare(torch,z):
    """Channels are same-side left, same-side right, ankles, knees."""
    a,b = z[...,[2,3,2,0]],z[...,[0,1,3,1]]
    valid = (a>1e-4)&(a<1e4)&(b>1e-4)&(b<1e4)
    gap = torch.where(valid,a-b,0.)
    rel = torch.where(valid,2*gap.abs()/(a+b),0.)
    signs = (gap>EPS).to(torch.int8)-(gap< -EPS).to(torch.int8)
    p,q = signs[:,:,0],signs[:,:,1]
    return dict(depth=z,valid=valid,gap=gap,relative=rel,signs=signs,
                stable=torch.where(p==q,p,0))


def main(panel,pin,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"one GPU")
    receipt(panel,pin,versions())
    w = read(panel/"windows.npz")
    require(len(w["sizes"])==2720,"window layout")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=4*2**30,"reserve")
    torch.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(device=torch.cuda.get_device_name(),host=os.uname().nodename,
         pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,free=free,cap_gib=2,
         seed=20270102,dtype="float32 median, float64 differences",torch=torch.__version__,epsilon=EPS,batch=2720,
         python=sys.version,cuda=torch.version.cuda,numpy=np.__version__))
    start = time.monotonic()
    with torch.inference_mode():
        values = medians(torch,torch.as_tensor(w["pixels"],device="cuda"),
                         torch.as_tensor(w["sizes"],device="cuda"))
        batch = compare(torch,values.reshape(85,4,2,4))
        raw = {k:v.cpu().numpy() for k,v in batch.items()}
    elapsed = time.monotonic()-start
    if shared:
        time.sleep(4*elapsed)
    np.savez(out/"trace.npz",**raw)
    stats = dict(seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20,batches=1)
    dump(out/"work.json",stats)
    dump(out/"seal.json",dict(parent=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats)
    print("measure",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--shared",action="store_true")
    main(**vars(p.parse_args()))
