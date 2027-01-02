"""Apply eight locked linear and quadratic heads to single-photo inputs on one GPU.

python -B scripts/mq185_apply.py PANEL PIN NEW_DIR [--shared]
Output batch and singleton fold margins. No hit masks, prompts or answer keys.
"""
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from mq185_data import require, digest, dump, receipt, versions, array
from mq181_apply import project

HEADS = ("C","B","D","R","S","F","Y","Swap")


def code():
    return versions()+[digest(Path(__file__))]


def infer(torch,x,s,mean,scale,w,offset,beta):
    """Use anatomical order. Only Y substitutes vertical position for optical depth."""
    z = project(torch,x,mean,scale,w,offset)
    c,b = z[:,:,1,0],z[:,:,2,1]
    v = (x[None]-mean[:,None,:16])/scale[:,None,:16]
    v = torch.cat((torch.ones_like(v[:,:,:1]),v),2)
    amp = torch.bmm(v,beta.flatten(1,2).transpose(1,2)).reshape(len(beta),len(x),5,2)
    dy = x[:,13:16:2]-x[:,9:12:2]
    y = torch.where((s!=0)&(dy.abs()>1e-12),dy.sign(),0.)
    def change(j,bits):
        return (amp[:,:,j]*bits[None]).sum(2)
    d = change(0,s)
    return torch.stack((c,b,c+d,c+change(1,s),c+.6*d,c+change(4,s),
                        c+change(2,y),c+change(1,s.flip(1))),dim=2)


def main(panel,pin,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.is_available() and torch.cuda.device_count()==1,"one GPU")
    receipt(panel,pin,versions())
    obs = array(panel/"features.npz")
    bank = array(panel/"weights.npz")
    require(set(obs)=={"x","s"} and obs["x"].shape==(85,16) and obs["s"].shape==(85,2)
            and np.isin(obs["s"],[-1,0,1]).all(),"observations")
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=4*2**30,"reserve")
    torch.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(device=torch.cuda.get_device_name(),host=os.uname().nodename,
         pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,free=free,cap_gib=2,
         seed=20270102,dtype="float64",torch=torch.__version__,heads=HEADS,
         python=sys.version,cuda=torch.version.cuda,numpy=np.__version__))
    start = time.monotonic()
    with torch.inference_mode():
        def gpu(a):
            return torch.as_tensor(a,device="cuda",dtype=torch.float64)
        x,s = gpu(obs["x"]),gpu(obs["s"])
        args = [gpu(bank[t]) for t in ("mean","scale","w","offset","beta")]
        batch = infer(torch,x,s,*args).cpu().numpy()
        first = time.monotonic()-start
        one = torch.cat([infer(torch,x[i:i+1],s[i:i+1],*args) for i in range(len(x))],1).cpu().numpy()
    elapsed = time.monotonic()-start
    if shared:
        time.sleep(4*elapsed)
    require(batch.shape==one.shape==(13,85,len(HEADS)) and np.isfinite(batch).all(),"shape")
    np.testing.assert_allclose(batch,one,atol=1e-9,rtol=1e-11)
    np.savez(out/"margins.npz",batch=batch,single=one)
    stats = dict(seconds=elapsed,batch_seconds=first,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump(out/"work.json",stats)
    dump(out/"seal.json",dict(parent=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats)
    print("apply",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    p.add_argument("--shared",action="store_true")
    main(**vars(p.parse_args()))
