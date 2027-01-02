"""Apply the six frozen distance models to MQ181 normalized keypoints on CUDA.

python -B scripts/mq195_apply.py MQ181_PANEL MQ194_FIT NEW_DIR [--shared]
Save per-fold batch and single-image scores without reading any actions or hits.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from mq180_data import require, digest, dump, same, sign
from mq193_fit import sources, seal
from mq194_fit import code as model_code
from mq194_check import solution
from mq195_views import project, MODELS

PLAN = Path(__file__).resolve().parents[1]/"reports/mq195_photos/protocol.md"
PIN = "a0640e789d8868ecf83ae6bdfbc0455cc02f99bf137ffb26e8b31ff09dd8ba9a"
PHOTO = "abb086d4f4107d91746b62f4d177440a1181decdd44de477b1eac59ceca7f5d2"
FIT = "bfcfa2459a2095749c32b0f53a0ec6ed7d518892debe47ee824fa289fcc599dd"


def code():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,PHOTO,FIT]+model_code()+sources("194_check","195_views","195_apply")


def parameters(fit):
    a = solution(fit,FIT)
    require((a["scale"]>0).all(),"scales")
    return [a[k] for k in ("mean","scale","theta")]


def main(panel,fit,out,shared=False):
    version = code()
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-") and
            torch.cuda.device_count()==1 and torch.cuda.is_available(),"single card")
    require(digest(panel/"seal.json")==PHOTO,"input pin")
    meta = json.loads((panel/"seal.json").read_bytes())
    require(digest(panel/"features.npy")==meta["files"]["features.npy"],"input digest")
    x = np.load(panel/"features.npy",allow_pickle=False)
    require(x.shape==(85,16) and x.dtype==np.float64 and np.isfinite(x).all(),"features")
    params = parameters(fit)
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
    np.testing.assert_allclose(batch,single,rtol=0.,atol=1e-6)
    same(sign(batch),sign(single))
    same(sign(batch.mean(0)),sign(single.mean(0)))
    np.savez(out/"margins.npz",batch=batch,single=single)
    stats = dict(batch_with_transfer_s=elapsed,single_check_s=cost,
                 single_gap_mm=float(abs(batch-single).max()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump(out/"work.json",stats)

    print(stats)
    seal(out,version,PHOTO)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    for s in ("fit","out"):
        p.add_argument(s,type=Path)
    p.add_argument("--shared",action="store_true")
    main(**vars(p.parse_args()))
