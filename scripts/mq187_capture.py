"""Capture full-frame offline Depth Pro maps and local comparisons on one GPU.

PYTHONPATH=src python -B scripts/mq187_capture.py RAW PARTS RUN PIN MODEL OUT [--shared]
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
from mq187_data import ORDER, frames, same, versions, receipt, array, require, SIZE, digest, dump


def code():
    return versions()+[REV,SNAP,digest(ENGINE)]+[digest(Path(__file__).with_name("mq"+k+".py"))
            for k in ("173_capture","183_data","183_measure","187_capture")]


def measure(torch,grid,xy,device):
    bounds = boxes(xy,np.array(grid.shape[:0:-1]))[:2]
    cells = list(extract(grid,bounds))
    sizes = np.array([len(c) for c in cells])
    flat = np.full((16,max(sizes)),np.inf,np.float32)
    for i,c in enumerate(cells):
        flat[i,:len(c)] = c
    z = medians(torch,torch.as_tensor(flat,device=device),torch.as_tensor(sizes,device=device))
    result = compare(torch,z.reshape(1,2,2,4))
    return {k:v[0].cpu().numpy() for k,v in result.items()}


def recover(root,i,key):
    folders = sorted(root.glob(f"clip{i}.a*"))
    done = [p for p in folders if (p/"seal.json").is_file()]
    require(len(done)<=1,"ambiguous attempts")
    if not done:
        return None
    p = done[0]
    record = receipt(p,digest(p/"seal.json"),code())
    require(record["key"]==key and record["clip"]==i,"incompatible capture")
    n = record["images"]
    expected = {"config.json","trace.npz","work.json"}|{f"pair{j}.npz" for j in range(n)}
    require(set(record["files"])==expected and n>0 and n%2==0,"incomplete shard")
    return p


def capture(raw,parts,run,pin,model,out,shared=False):
    import av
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
    ledger = json.loads((panel/"frames.json").read_bytes())
    data = array(panel/"points.npz")
    points = data["uv"][:,4:8]
    key = dict(panel=pin,model=REV,seed=20270102,torch=str(torch.__version__),
               python=sys.version,cuda=torch.version.cuda,transformers=transformers.__version__,
               av=av.__version__,numpy=np.__version__,dtype="float32",tf32=False,
               device=torch.cuda.get_device_name(),cap=.18,shared=shared)
    root = out.with_name(out.name+"-clips")
    require(not root.is_symlink() and not out.exists(),"new global receipt")
    root.mkdir(exist_ok=True)
    saved = {i:p for i in ORDER if (p:=recover(root,i,key)) is not None}
    start = time.monotonic()
    loaded = 0.
    reused = sorted(saved)
    print("reused",reused,flush=True)
    if len(reused)!=len(ORDER):
        torch.manual_seed(20270102)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free,total = torch.cuda.mem_get_info()
        require(free>30*2**30,"reserve")
        torch.cuda.set_per_process_memory_fraction(.18)
        torch.cuda.reset_peak_memory_stats()
        config = dict(key=key,host=os.uname().nodename,pid=os.getpid(),free=free,
                      uuid=os.environ["CUDA_VISIBLE_DEVICES"])
        init = time.monotonic()
        net = engine.Depth3DEstimator(str(model),device="cuda")
        net.model.float().eval()
        require(not net.model.training and all(p.dtype==torch.float32 for p in net.model.parameters()),"precision")
        torch.cuda.synchronize()
        loaded = time.monotonic()-init
        print("loaded",loaded,flush=True)
        for ordinal,imgs,info in frames(raw,parts,run/"video.json",data["counts"].tolist(),reused):
            require(json.loads(json.dumps(info))==ledger[str(ordinal)],"frame decode")
            mask = (data["clip"]==ordinal).repeat(2)
            target = points[mask]
            attempt = 1+len(list(root.glob(f"clip{ordinal}.a*")))
            shard = root/f"clip{ordinal}.a{attempt}"
            shard.mkdir()
            dump(shard/"config.json",config)
            first = time.monotonic()
            print("starting",ordinal,len(target),shard.name,flush=True)
            times,records = [],[]
            for i,(rgb,xy) in enumerate(zip(imgs,target,strict=True)):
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
                np.savez(shard/f"pair{i}.npz",depth=z,f=f)
                times.append(elapsed)
                print("pair",i,"seconds",round(elapsed,4),flush=True)
                if shared:
                    time.sleep(max(1,4*elapsed))
            np.savez(shard/"trace.npz",**{k:np.stack([r[k] for r in records]) for k in records[0]})
            dump(shard/"work.json",dict(pair_seconds=times,seconds=time.monotonic()-first))
            dump(shard/"seal.json",dict(code=code(),key=key,clip=ordinal,images=len(imgs),
                 files={p.name:digest(p) for p in sorted(shard.iterdir())}))
            saved[ordinal] = shard
            print("finished",ordinal,digest(shard/"seal.json"),flush=True)
    traces,times,index = [],[],{}
    for i in ORDER:
        p = saved[i]
        index[str(i)] = dict(name=p.name,pin=digest(p/"seal.json"))
        t = json.loads((p/"work.json").read_bytes())["pair_seconds"]
        require(len(t)==len(ledger[str(i)]["hashes"]),"times")
        traces.append(array(p/"trace.npz"))
        require(len(traces[-1]["stable"])==len(t),"trace")
        times.extend(t)
    require(len(times)==112,"coverage")
    out.mkdir()
    np.savez(out/"trace.npz",**{k:np.concatenate([t[k] for t in traces]) for k in traces[0]})
    stats = dict(init_seconds=loaded,seconds=time.monotonic()-start,pairs=len(times),
                 inference_seconds=sum(times),reused=reused,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    dump(out/"work.json",stats)
    dump(out/"clips.json",index)
    dump(out/"seal.json",dict(parent=pin,code=code(),key=key,
                              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(stats)
    print("capture",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("raw","parts","run","pin","model","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    p.add_argument("--shared",action="store_true")
    capture(**vars(p.parse_args()))
