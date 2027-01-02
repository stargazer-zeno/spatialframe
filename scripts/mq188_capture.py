"""Acquire native depth in recoverable per-clip attempts and publish a phase index.

PYTHONPATH=src python -B scripts/mq188_capture.py RUN PANEL_PIN CACHE MODEL STORE PHASE
PHASE legacy verifies and imports archived measurements. first/pilot/full execute on one GPU.
"""
import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from mq173_capture import ENGINE, REV, SNAP
from mq183_check import reference
from mq186_capture import code as first_code
from mq187_capture import code as second_code, measure
from mq188_data import (OLD, ALL, PILOT, read_panel, indices, sources, SIZE, receipt, array, same,
                        require, digest, run as history, write)
from mq188_media import (code as media_code, locate, json_at, index, attempt, finish, resume, rgb)

ORDERS = dict(legacy=tuple(range(9)),first=PILOT[:-1],pilot=PILOT,full=ALL)


def code():
    return media_code()+[REV,SNAP,digest(ENGINE)]+sources("173_capture","183_data","183_measure",
              "183_check","186_capture","187_capture","188_capture")


def compare(raw,expected,main=False):
    for k,ref in raw.items():
        a = ref[0] if main else ref
        z = expected[k]
        if k=="relative":
            np.testing.assert_allclose(a,z,atol=1e-13,rtol=1e-13)
        else:
            same(a,z)


def import_archive(root,data,store,cache,pin):
    """Copy only small trace arrays. Deeply validate archived native depth at import."""
    for k,(tag,parent,seal) in enumerate(OLD):
        src = history(root,tag)
        cap = src/"capture"
        meta = receipt(cap,seal,second_code() if k else first_code())
        require(meta["parent"]==parent,"previous panel")
        trace = array(cap/"trace.npz")
        if k:
            ledger = json_at(cap/"clips.json")
        offset = 0
        for i in (range(1,9) if k else (0,)):
            _,m = indices(data,i)
            n = int(m.sum())
            locate(cache,i,pin,n,True)
            key = dict(panel=pin,code=code(),media=digest(index(cache,i)),archive=seal)
            if resume(store,i,key,n,True) is not None:
                print("reuse old",i,flush=True)
                offset += n
                continue
            if k:
                x = ledger[str(i)]
                require(Path(x["name"]).name==x["name"] and x["name"].startswith(f"clip{i}.a"),"prior path")
                shard = src/"capture-clips"/x["name"]
                r = receipt(shard,x["pin"],second_code())
                require(r["clip"]==i and r["images"]==n and r["key"]==meta["key"],"prior shard")
                new = array(shard/"trace.npz")
                for name,b in trace.items():
                    same(new[name],b[offset:offset+n])
            else:
                records = []
                for j,xy in enumerate(data["uv"][m,4:8]):
                    a = array(cap/f"pair{j}.npz")
                    rec = {key:v[:2] for key,v in reference(a["depth"],xy)[0].items()}
                    compare(rec,{name:val[j] for name,val in trace.items()},True)
                    records.append(rec)
                new = {t:np.stack([r[t] for r in records]) for t in records[0]}
            require(new["stable"].shape==(n,2,4),"prior trace")
            d = attempt(store,i)
            np.savez(d/"trace.npz",**new)
            finish(d,i,n,key)
            offset += n
            print("imported",i,n,flush=True)
        require(offset==len(trace["stable"]),"prior coverage")


def source_key(pin,cache,i):
    key = dict(panel=pin,code=code(),media=digest(index(cache,i)))
    if i<9:
        key["archive"] = OLD[int(i>0)][2]
    return key


def validate(store,cache,pin,i,n,deep=False):
    item = json_at(index(store,i))
    key = item["key"]
    expected = source_key(pin,cache,i)
    if i>=9:
        cfg = key["runtime"]
        require(cfg["model"]==REV and cfg["dtype"]=="float32" and cfg["seed"]==20270102
                and cfg["tf32"] is False,"runtime")
        expected["runtime"] = cfg
    d,r = resume(store,i,expected,n,deep)
    files = {"trace.npz"}
    if i>=9:
        files.update(["config.json","work.json"]+[f"pair{j}.npz" for j in range(n)])
    require(set(r["files"])==files,"capture contents")
    return d,r


def scope(run,cache,pin,phase):
    if phase=="full":
        ready = json_at(cache/"ready.json")
        require(ready["archive"]==digest(run/"archive.json") and
                ready["clips"]==[digest(index(cache,i)) for i in ALL],"full video receipt")
    return ORDERS[phase]


def seal_phase(run,cache,store,phase,pin,data):
    order = scope(run,cache,pin,phase)
    entries = {}
    views = 0
    for i in order:
        n = int(indices(data,i)[1].sum())
        validate(store,cache,pin,i,n)
        entries[str(i)] = digest(index(store,i))
        views += n
    record = dict(panel=pin,code=code(),phase=phase,clips=entries,views=views)
    path = store/f"{phase}.json"
    if not path.exists():
        write(path,record)
    require(json_at(path)==record,"phase diverged")
    print("complete",phase,"clips",len(order),"images",views,"path",path.resolve(),"pin",digest(path))


def capture(run,pin,cache,model,store,phase,shared=False):
    data = read_panel(run/"panel",pin)
    order = scope(run,cache,pin,phase)
    store.mkdir(exist_ok=True)
    if phase=="legacy":
        import_archive(run.parent,data,store,cache,pin)
        seal_phase(run,cache,store,phase,pin,data)
        return
    import torch
    import transformers
    from PIL import Image, ImageOps
    from mirrorframe import depth_3d_local as engine
    require(__debug__ and torch.cuda.is_available() and torch.cuda.device_count()==1,"one GPU")
    require(Path(engine.__file__).resolve()==ENGINE and model.name==REV and
            digest(model/"symguard_snapshot.json")==SNAP,"model")
    torch.manual_seed(20270102)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free,total = torch.cuda.mem_get_info()
    require(free>30*2**30 and total>=75*2**30,"GPU memory")
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.cuda.reset_peak_memory_stats()
    cfg = dict(model=REV,seed=20270102,dtype="float32",tf32=False,torch=str(torch.__version__),
               cuda=torch.version.cuda,numpy=np.__version__,transformers=transformers.__version__,
               python=sys.version,device=torch.cuda.get_device_name())
    net = None
    t0 = time.monotonic()
    count,total_s = 0,0.
    for i in order:
        _,m = indices(data,i)
        n = int(m.sum())
        src,media = locate(cache,i,pin,n)
        if index(store,i).exists():
            _,r = validate(store,cache,pin,i,n,True)
            if i>=9:
                require(cfg==r["key"]["runtime"],"incompatible resume")
            print("skipped",i,n,flush=True)
            continue
        require(i>=9,"first import historical clips")
        key = dict(source_key(pin,cache,i),runtime=cfg)
        if net is None:
            init = time.monotonic()
            net = engine.Depth3DEstimator(str(model),device="cuda")
            net.model.float().eval()
            require(not net.model.training and all(p.dtype==torch.float32 for p in net.model.parameters()),
                    "precision")
            torch.cuda.synchronize()
            print("loaded",time.monotonic()-init,flush=True)
        start = time.monotonic()
        d = attempt(store,i)
        write(d/"config.json",dict(runtime=cfg,pid=os.getpid(),host=os.uname().nodename,cap=.18,
              shared=shared,free=free,visible=os.environ.get("CUDA_VISIBLE_DEVICES")))
        times,records = [],[]
        print("start",d.name,n,flush=True)
        for j,xy in enumerate(data["uv"][m,4:8]):
            im = Image.fromarray(rgb(src,media,j))
            t = time.monotonic()
            result = [net(view,[]) for view in (im,ImageOps.mirror(im))]
            torch.cuda.synchronize()
            elapsed = time.monotonic()-t
            z = np.stack([p["depth"] for p in result])
            f = np.array([p["f_px"] for p in result])
            require(z.shape==(2,SIZE[1],SIZE[0]) and z.dtype==np.float32 and
                    np.isfinite(f).all() and (f>0).all(),"depth map")
            records.append(measure(torch,z,xy,"cuda"))
            np.savez(d/f"pair{j}.npz",depth=z,f=f)
            times.append(elapsed)
            print("pair",i,j,"seconds",round(elapsed,4),flush=True)
            if shared:
                time.sleep(max(1,4*elapsed))
        np.savez(d/"trace.npz",**{k:np.stack([r[k] for r in records]) for k in records[0]})
        write(d/"work.json",dict(pair_seconds=times,seconds=time.monotonic()-start))
        finish(d,i,n,key)
        count += n
        total_s += sum(times)
        print("saved",i,digest(index(store,i)),flush=True)
    seal_phase(run,cache,store,phase,pin,data)
    print("new",count,"inference_s",total_s,"elapsed_s",time.monotonic()-t0,
          "peak_MiB",torch.cuda.max_memory_allocated()/2**20,"reserved_MiB",torch.cuda.max_memory_reserved()/2**20)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run","pin","cache","model","store"):
        p.add_argument(k,type=str if k=="pin" else Path)
    p.add_argument("phase",choices=ORDERS)
    p.add_argument("--shared",action="store_true")
    capture(**vars(p.parse_args()))
