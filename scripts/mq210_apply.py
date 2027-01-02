"""Apply MQ209 to the sealed MQ181 keypoint matrix without questions or hits.

python -B scripts/mq210_apply.py MQ181_PANEL MQ209_TRAIN NEW_DIR [--shared]
Save joint and scalar outputs for both batched and single-image passes.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep
import numpy as np
from mq180_data import require, receipt, digest, same, sign, dump
from mq193_fit import sources, seal
from mq209_data import SEED, TRAIN, axes, values
from mq209_train import network, name, read, code as trained

PLAN = Path(__file__).resolve().parents[1]/"reports/mq210_transfer/protocol.md"
PIN = "8e7333459d481a30679f6e98eeddf308cfe4427625f38cafcb27d04e1496f26f"
PHOTO = "abb086d4f4107d91746b62f4d177440a1181decdd44de477b1eac59ceca7f5d2"
FIT = "ef78723c31a476062e20ab076c724e2d6d37a37c06b0f71a14ca640975debd66"
NEW = ("DB","DC","SB","SC","GB","GC")


def code():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,PHOTO,FIT]+trained()+sources("210_apply")


def inputs(panel,fit):
    require(receipt(fit,FIT,trained())["parent"]==TRAIN,"model source")
    require(digest(panel/"seal.json")==PHOTO,"photo source")
    files = json.loads((panel/"seal.json").read_bytes())["files"]
    require(digest(panel/"features.npy")==files["features.npy"],"pose file")
    x = np.load(panel/"features.npy",allow_pickle=False)
    require(x.shape==(85,16) and x.dtype==np.float64 and np.isfinite(x).all(),"poses")
    return x


def forward(t,fit,x,device,single=False,shared=False):
    """One network per fold and training objective. Each row is independent."""
    require(x.ndim==2 and x.shape[1]==16 and np.isfinite(x).all(),"features")
    raw = np.full((2,13,len(x),32),np.nan)
    model = network(t).to(device).eval()
    data = t.as_tensor(x,device=device,dtype=t.float32)
    version = trained()
    with t.inference_mode():
        for h in range(13):
            start = monotonic()
            state = read(t,name(fit,h,512))
            m = state["meta"]
            require(m["held"]==h and m["seed"]==SEED+h and m["code"]==version
                    and m["step"]==512,"wrong fold")
            for j,key in enumerate(("model","scalar")):
                model.load_state_dict(state[key])
                y = t.cat([model(row[None]) for row in data]) if single else model(data)
                raw[j,h] = y.cpu().numpy()
            if shared:
                sleep(max(.01,4*(monotonic()-start)))
    require(np.isfinite(raw).all(),"predictions")
    q = raw[0,:,:,:30].reshape(13,len(x),10,3)
    v = np.concatenate((raw[0,:,:,30:],raw[1,:,:,30:],values(q)),axis=-1)
    return q,v


def compare(a,b):
    q,v = a
    q1,v1 = b
    require(q.shape==q1.shape==(13,v.shape[1],10,3) and
            v.shape==v1.shape==(13,q.shape[1],len(NEW)),"layout")
    same(axes(q)[2],axes(q1)[2])
    same(sign(v),sign(v1))
    same(sign(v.mean(0)),sign(v1.mean(0)))
    return dict(joint_gap=float(abs(q-q1).max()),margin_gap=float(abs(v-v1).max()),
                individual=int(v.size),averaged=int(v[0].size),different=0)


def apply(panel,fit,out,shared=False):
    import torch as t
    version = code()
    x = inputs(panel,fit)
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and t.cuda.is_available() and t.cuda.device_count()==1,"single card")
    t.set_num_threads(1)
    t.manual_seed(SEED)
    t.backends.cuda.matmul.allow_tf32 = False
    t.use_deterministic_algorithms(True)
    free,total = t.cuda.mem_get_info()
    require(free>=4*2**30,"reserve")
    t.cuda.set_per_process_memory_fraction(2*2**30/total,0)
    out.mkdir()
    dump(out/"config.json",dict(pid=os.getpid(),gpu=t.cuda.get_device_name(),
         uuid=os.environ["CUDA_VISIBLE_DEVICES"],seed=SEED,tf32=False,shared=shared,
         free=free,cap_gib=2,python=sys.version,torch=str(t.__version__),cuda=t.version.cuda,
         numpy=np.__version__,fit=FIT,panel=PHOTO))
    start = monotonic()
    q,v = forward(t,fit,x,"cuda",shared=shared)
    bt = monotonic()-start
    start = monotonic()
    sq,sv = forward(t,fit,x,"cuda",single=True,shared=shared)
    st = monotonic()-start
    np.savez(out/"margins.npz",joints=q,batch=v,single_joints=sq,single=sv)
    work = dict(batch_s=bt,single_s=st,peak_mib=t.cuda.max_memory_allocated()/2**20,
                models=NEW,rows=len(x),folds=13,comparison=compare((q,v),(sq,sv)))
    dump(out/"work.json",work)
    print(work)
    seal(out,version,PHOTO)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("panel","fit","out"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("--shared",action="store_true")
    apply(**vars(cli.parse_args()))
