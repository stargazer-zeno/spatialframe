"""Run and seal MQ189 person proposals and all poses on the fixed RGB batch.

python -B scripts/mq189_capture.py CACHE MODELS NEW_DIR [--shared]
Expects the MQ33 pose profile on one GPU. No joint projections or targets.
"""
import argparse
from pathlib import Path
import os
import sys
from time import monotonic, sleep

import numpy as np
from PIL import Image
from mq33_inputs import WEIGHTS, verify_models, sources as instrument_code
from mq33_backends import Instruments, versions
from mq33_routing import regions, choose
from mq188_media import locate, rgb, json_at, index, code as media_code
from mq188_data import SIZE, sources, same, require, digest, write

PLAN = Path(__file__).resolve().parents[1]/"reports/mq189_pose/protocol.md"
PIN = "66f4eb67163bca3dbec51a7a5ae075434f91ad0b012f000b839fd93ca219e4aa"
PANEL = "492481fac0556588ea499710b125f8c9a6a684764abdc3f015e4553f23dcf146"
CLIPS = (30,31)
ROUTES = ("frame","largest")


def code():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN]+media_code()+list(instrument_code().values())+sources("189_capture")


def inputs(cache):
    clips,hashes,photos = {},[],[]
    for i in CLIPS:
        d,r = locate(cache,i,PANEL,8,True)
        meta = json_at(d/"frames.json")
        ids = [r["files"][f"{j}.rgb"][1] for j in range(8)]
        require(meta["hashes"]==ids and meta["sample"]==[0,50,100,150],"sample")
        clips[str(i)] = digest(index(cache,i))
        hashes.extend(ids)
        photos.extend((d,r,j) for j in range(8))
    require(len(set(hashes))==16,"duplicate frames")
    return dict(panel=PANEL,media=clips,hashes=hashes),photos


def route(detections):
    request = dict(noun=None,cue="plain")
    boxes,info = regions(request,{"person":detections},tuple(map(int,SIZE)))
    choices = {k:list(choose(k,"",request,boxes,info)) for k in ROUTES}
    return dict(boxes=[list(b) for b in boxes],info=info,choices=choices)


def gpu_setup():
    import torch
    require(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-")
            and torch.cuda.is_available() and torch.cuda.device_count()==1,"one GPU")
    free,total = torch.cuda.mem_get_info()
    require(free>12*2**30,"headroom")
    torch.cuda.set_per_process_memory_fraction(8*2**30/total,0)
    torch.set_num_threads(2)
    torch.manual_seed(20261226)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch,dict(device=torch.cuda.get_device_name(),uuid=os.environ["CUDA_VISIBLE_DEVICES"],
                      free=free,cap_gib=8,seed=20261226,pid=os.getpid(),python=sys.version,
                      cuda=torch.version.cuda,torch=torch.__version__,numpy=np.__version__)


def seal(out,version,**meta):
    files = {f.name:digest(f) for f in sorted(out.iterdir())}
    write(out/"seal.json",dict(code=version,files=files,**meta))
    print("seal",digest(out/"seal.json"))


def capture(cache,models,out,shared=False):
    version = code()
    manifest,photos = inputs(cache)
    verify_models(models)
    torch,config = gpu_setup()
    out.mkdir()
    write(out/"config.json",dict(**config,shared=shared,packages=versions(),weights=WEIGHTS))
    start = monotonic()
    tool = Instruments(models)
    init = monotonic()-start
    rows = []
    for i,photo in enumerate(photos):
        im = Image.fromarray(rgb(*photo))
        t = monotonic()
        raw = tool.detect(im,"person")
        result = route(raw)
        dt = monotonic()-t
        if shared:
            sleep(dt*4)
        t = monotonic()
        pts = tool.joints(im,result["boxes"])
        row = dict(i=i,sha=manifest["hashes"][i],detections=raw,**result,joints=pts,
                   detector_seconds=dt,pose_seconds=monotonic()-t,evidence_verified=False)
        rows.append(row)
        print("observed",i+1,flush=True)
    work = dict(images=len(rows),poses=sum(len(r["boxes"]) for r in rows),init_seconds=init,
                detector_seconds=sum(r["detector_seconds"] for r in rows),
                pose_seconds=sum(r["pose_seconds"] for r in rows),elapsed=monotonic()-start,
                peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"observations.json",rows)
    write(out/"work.json",work)
    print(work)
    seal(out,version,manifest=manifest)


def recover(cache,out,pin):
    from mq188_data import receipt
    r = receipt(out,pin,code())
    manifest,photos = inputs(cache)
    require(r["manifest"]==manifest and json_at(out/"config.json")["weights"]==WEIGHTS,"source")
    rows = json_at(out/"observations.json")
    require(len(rows)==len(photos),"coverage")
    for i,row in enumerate(rows):
        require(row["i"]==i and row["sha"]==manifest["hashes"][i]
                and row["evidence_verified"] is False,"binding")
        for k,v in route(row["detections"]).items():
            require(v==row[k],"selection")
        joints = np.asarray(row["joints"])
        require(joints.shape==(len(row["boxes"]),133,3) and np.isfinite(joints).all(),"poses")
    same(json_at(out/"work.json")["poses"],sum(len(r["boxes"]) for r in rows))
    return rows,photos


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("cache","models","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--shared",action="store_true")
    capture(**vars(p.parse_args()))
