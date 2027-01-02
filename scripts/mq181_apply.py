"""Apply frozen MQ180 models to 85 pose vectors on one GPU, without voting.

python -B scripts/mq181_apply.py PANEL PIN MQ180 NEW_DIR [--shared]
Output per-fold continuous predictions, config and cost. No fitting or scoring.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from mq180_data import require, receipt, versions, digest, dump
from mq180_fit import MODELS, code

FIT = "4afaf406a20594460bae87074adb80361143efb86baaf47fb7b1b66522595f40"
TRAIN = "b69833662eb8d31cbe63789c099ca2e0fb2c82a43732c9f1c02f5c6b80c43907"


def frozen(folder):
    meta = receipt(folder/"fit",FIT,code())
    require(meta["parent"]==TRAIN,"training parent")
    cfg = json.loads((folder/"fit/config.json").read_bytes())
    require(cfg["models"]==list(MODELS) and cfg["dtype"]=="float64","fit config")
    with np.load(folder/"fit/held.npz",allow_pickle=False) as a:
        ps = [a[k] for k in ("mean","scale","weights","offset")]
    require([x.shape for x in ps]==[(13,152),(13,152),(13,152,5,2),(13,2)] and
            (ps[1]>0).all() and all(x.dtype==np.float64 and np.isfinite(x).all() for x in ps),
            "frozen model")
    return ps


def project(torch,x,mean,scale,weights,offset):
    i,j = torch.triu_indices(16,16,device=x.device)
    cols = torch.cat([x,x[:,i]*x[:,j]],dim=1)
    norm = (cols[None]-mean[:,None])/scale[:,None]
    dot = torch.bmm(norm,weights.flatten(2))
    return dot.reshape(len(mean),len(x),5,2)+offset[:,None,None,:]


def sources():
    return code()+[FIT,TRAIN,digest(Path(__file__))]


def main(panel,pin,old,out,shared=False):
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"single card")
    require(digest(panel/"seal.json")==pin,"input pin")
    meta = json.loads((panel/"seal.json").read_bytes())
    require(digest(panel/"features.npy")==meta["files"]["features.npy"],"input digest")
    x = np.load(panel/"features.npy",allow_pickle=False)
    require(x.shape==(85,16) and x.dtype==np.float64 and np.isfinite(x).all(),"features")
    receipt(old/"panel",TRAIN,versions())
    params = frozen(old)
    torch.set_num_threads(1)
    torch.manual_seed(20270102)
    torch.backends.cuda.matmul.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>=4*2**30,"reserve")
    torch.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(device=torch.cuda.get_device_name(),host=os.uname().nodename,
         pid=os.getpid(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],shared=shared,free=free,cap_gib=2,
         models=MODELS,seed=20270102,dtype="float64",torch=torch.__version__,
         python=sys.version,cuda=torch.version.cuda,numpy=np.__version__))
    with torch.inference_mode():
        t = time.monotonic()
        a,*p = [torch.as_tensor(v,device="cuda") for v in [x,*params]]
        batch = project(torch,a,*p).cpu().numpy()
        elapsed = time.monotonic()-t
        start = time.monotonic()
        single = []
        for row in a:
            one = time.monotonic()
            single.append(project(torch,row[None],*p).cpu().numpy())
            if shared:
                time.sleep(max(.01,4*(time.monotonic()-one)))
        single = np.concatenate(single,axis=1)
        cost = time.monotonic()-start
    require(np.isfinite(batch).all(),"nonfinite result")
    np.testing.assert_allclose(batch,single,rtol=1e-11,atol=1e-9)
    np.savez(out/"margins.npz",batch=batch,single=single)
    stats = dict(batch_with_transfer_s=elapsed,single_check_s=cost,
                 single_gap_mm=float(abs(batch-single).max()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump(out/"work.json",stats)
    dump(out/"seal.json",dict(parent=pin,code=sources(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats)
    print("apply",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    for s in ("old","out"):
        p.add_argument(s,type=Path)
    p.add_argument("--shared",action="store_true")
    main(**vars(p.parse_args()))
