"""Precompute a frozen leave-one-person-out response table for every possible leg sign.

python -B scripts/mq188_bank.py RUN PANEL_PIN NEW_DIR [--shared]
Use only 2D projections, fold identity and frozen parameters. No evaluation masks.
"""
import argparse
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np
from mq180_data import sign
from mq185_data import parameters, WEIGHTS
from mq185_apply import infer, HEADS
from mq185_check import cpu
from mq188_data import versions, sources, write, read_panel, require, digest, same, receipt, array

TERNARY = np.array(list(product((-1,0,1),repeat=2)))


def code():
    return versions()+[WEIGHTS]+sources("181_check","185_apply","185_check","188_bank")


def lookup(table,s):
    require(s.shape==(len(table),2) and np.isin(s,[-1,0,1]).all(),"fold signs")
    return table[np.arange(len(s)),(s[:,0]+1).astype(int)*3+(s[:,1]+1).astype(int)]


def build(torch,x,subject,params,device):
    require(x.shape==(len(subject),16) and all(len(v)==13 for v in params),"panel")
    same(np.unique(subject),np.arange(13))
    out = np.empty((len(x),9,len(HEADS)))
    peak = 0.
    with torch.inference_mode():
        def tensor(a):
            return torch.as_tensor(a,dtype=torch.float64,device=device)
        for j in range(13):
            mask = subject==j
            args = [a[j:j+1] for a in params]
            inputs = x[mask].repeat(9,0)
            s = np.tile(TERNARY,(int(mask.sum()),1))
            z = infer(torch,tensor(inputs),tensor(s),*map(tensor,args))[0].cpu().numpy()
            ref = cpu(inputs,s,args)[0]
            np.testing.assert_allclose(z,ref,atol=1e-8,rtol=0)
            same(sign(z),sign(ref))
            out[mask] = z.reshape(-1,9,len(HEADS))
            peak = max(peak,float(abs(z-ref).max()))
    require(np.isfinite(out).all(),"margins")
    np.testing.assert_allclose(out[:,:,:2],out[:,[4]*9,:2],atol=1e-8,rtol=0)
    same(out[:,4,2:],out[:,4,:1].repeat(6,1))
    return out,peak


def read(bank,pin,panel):
    r = receipt(bank,pin,code())
    require(r["panel"]==panel,"bank panel")
    return array(bank/"table.npz")["z"]


def main(run,pin,out,shared=False):
    import torch
    require(__debug__ and torch.cuda.is_available() and torch.cuda.device_count()==1 and
            os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"),"one GPU")
    data = read_panel(run/"panel",pin)
    params = parameters(run.parent)
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>4*2**30,"reserve")
    torch.cuda.set_per_process_memory_fraction(2*2**30/total)
    out.mkdir()
    write(out/"config.json",dict(pid=os.getpid(),host=os.uname().nodename,torch=torch.__version__,
           cuda=torch.version.cuda,numpy=np.__version__,python=sys.version,seed=20270102,shared=shared,
           device=torch.cuda.get_device_name(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],dtype="float64"))
    start = time.monotonic()
    z,gap = build(torch,data["x"],data["subject"].repeat(2),params,"cuda")
    elapsed = time.monotonic()-start
    if shared:
        time.sleep(elapsed*4)
    stats = dict(heads=HEADS,views=len(z),folds=13,sign_pairs=9,checked=int(z.size),
                 missing_cases=len(z)*6,max_gap_mm=gap,sign_disagreements=0,seconds=elapsed,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    np.savez(out/"table.npz",z=z)
    write(out/"summary.json",stats)
    write(out/"seal.json",dict(panel=pin,code=code(),files={p.name:digest(p) for p in out.iterdir()}))
    print(stats)
    print("bank",digest(out/"seal.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("pin")
    cli.add_argument("out",type=Path)
    cli.add_argument("--shared",action="store_true")
    main(**vars(cli.parse_args()))
