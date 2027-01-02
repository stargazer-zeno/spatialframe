"""Capture full-frame offline Depth Pro maps and local comparisons on one GPU.

PYTHONPATH=src python -B scripts/mq186_capture.py RAW PARTS RUN PIN MODEL NEW [--shared]
No 3D labels or selection masks enter the image estimator. Preserve native maps locally.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from mq173_capture import ENGINE, REV, SNAP
from mq183_measure import compare, medians
from mq183_data import boxes, extract
from mq186_data import frames, same, versions, receipt, array, require, SIZE, digest, dump


def code():
    return versions()+[REV,SNAP,digest(ENGINE)]+[digest(Path(__file__).with_name("mq"+k+".py"))
            for k in ("173_capture","183_data","183_measure","186_capture")]


def measure(torch,grid,xy,device):
    bounds = boxes(xy,np.array(grid.shape[:0:-1]))[:1]
    cells = list(extract(grid,bounds))
    sizes = np.array([len(c) for c in cells])
    flat = np.full((8,max(sizes)),np.inf,np.float32)
    for i,c in enumerate(cells):
        flat[i,:len(c)] = c
    z = medians(torch,torch.as_tensor(flat,device=device),torch.as_tensor(sizes,device=device))
    result = compare(torch,z.reshape(1,1,2,4))
    return {k:v[0,0].cpu().numpy() for k,v in result.items()}


def capture(raw,parts,run,pin,model,out,shared=False):
    import torch
    import transformers
    from PIL import Image, ImageOps
    from mirrorframe import depth_3d_local as engine
    require(__debug__ and torch.cuda.device_count()==1 and torch.cuda.is_available() and
            os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"),"one GPU")
    require(Path(engine.__file__).resolve()==ENGINE and model.name==REV and
            digest(model/"symguard_snapshot.json")==SNAP,"engine or snapshot")
    panel = run/"panel"
    require(receipt(panel,pin,versions())["video"]==digest(run/"video.json"),"video receipt")
    imgs,hashes,_ = frames(raw,parts,run/"video.json")
    require(json.loads((panel/"frames.json").read_bytes())==hashes,"frame decode")
    points = array(panel/"points.npz")["uv"][:,4:8]
    torch.manual_seed(20270102)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>30*2**30,"reserve")
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.cuda.reset_peak_memory_stats()
    out.mkdir()
    dump(out/"config.json",dict(host=os.uname().nodename,pid=os.getpid(),seed=20270102,
        free=free,shared=shared,uuid=os.environ["CUDA_VISIBLE_DEVICES"],cap=.18,device=torch.cuda.get_device_name(),
        dtype="float32",torch=torch.__version__,transformers=transformers.__version__,
        cuda=torch.version.cuda,python=sys.version,numpy=np.__version__,model=REV))
    start = time.monotonic()
    net = engine.Depth3DEstimator(str(model),device="cuda")
    net.model.float().eval()
    require(not net.model.training and all(p.dtype==torch.float32 for p in net.model.parameters()),"precision")
    torch.cuda.synchronize()
    loaded = time.monotonic()-start
    print("loaded",loaded,flush=True)
    times,records = [],[]
    for i,(rgb,xy) in enumerate(zip(imgs,points,strict=True)):
        im = Image.fromarray(rgb)
        t = time.monotonic()
        result = [net(view,[]) for view in (im,ImageOps.mirror(im))]
        torch.cuda.synchronize()
        elapsed = time.monotonic()-t
        z = np.stack([p["depth"] for p in result])
        f = np.array([p["f_px"] for p in result])
        require(z.shape==(2,SIZE[1],SIZE[0]) and z.dtype==np.float32 and
                np.isfinite(f).all() and (f>0).all(),"map")
        records.append(measure(torch,z,xy,"cuda"))
        np.savez(out/f"pair{i}.npz",depth=z,f=f)
        times.append(elapsed)
        print("pair",i,"seconds",round(elapsed,4),flush=True)
        if shared:
            time.sleep(max(1,4*elapsed))
    np.savez(out/"trace.npz",**{k:np.stack([r[k] for r in records]) for k in records[0]})
    stats = dict(init_seconds=loaded,seconds=time.monotonic()-start,pair_seconds=times,
                 inference_seconds=sum(times),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump(out/"work.json",stats)
    dump(out/"seal.json",dict(parent=pin,code=code(),files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats)
    print("capture",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","parts","run","pin","model","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    p.add_argument("--shared",action="store_true")
    capture(**vars(p.parse_args()))
