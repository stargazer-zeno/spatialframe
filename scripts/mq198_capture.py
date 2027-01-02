"""Capture and seal MQ198 automatic poses without loading reference coordinates.

python -B scripts/mq198_capture.py CACHE PANEL MQ190_CAPTURE MODELS NEW_DIR [--shared]
Each observation is written immediately. Only a complete sealed set is scored.
"""
import argparse
from pathlib import Path
from time import monotonic, sleep
import numpy as np
from PIL import Image
from mq33_inputs import WEIGHTS, verify_models
from mq33_backends import Instruments, versions
from mq188_data import sources, require, write, receipt, digest
from mq188_media import locate, json_at, index, rgb
from mq189_capture import gpu_setup, seal, PANEL
from mq190_capture import code as previous, select
from mq198_sample import code as sampled, CLIPS, OLD, ARCHIVE

SAMPLE = "b6e9a1cf98b2338c5c5756ffd174087f6596429790258f9d493992324e718267"


def code():
    return sampled()+previous()+[SAMPLE]+sources("198_capture")


def records(panel):
    require(receipt(panel,SAMPLE,sampled())["parent"]==ARCHIVE,"sample archive")
    rows = json_at(panel/"sample.json")
    require([q["clip"] for q in rows]==list(CLIPS),"clip order")
    return rows


def validate(row,i,expected):
    require(row["i"]==i and row["sha"]==expected and row["evidence_verified"] is False,"identity")
    for k,v in select(row["detections"]).items():
        require(row[k]==v,"policy")
    p = np.asarray(row["joints"])
    require(p.shape==(len(row["boxes"]),133,3) and np.isfinite(p).all(),"pose")
    require(min(row["pose_seconds"],row["detector_seconds"])>=0,"times")


def capture(cache,panel,prior,models,out,shared=False):
    version = code()
    roster = records(panel)
    require(digest(prior/"seal.json")==OLD and
            digest(prior/"config.json")==json_at(prior/"seal.json")["files"]["config.json"],"legacy")
    ref = json_at(prior/"config.json")
    verify_models(models)
    torch,cfg = gpu_setup()
    pkg = versions()
    require(pkg==ref["packages"] and cfg["seed"]==ref["seed"] and ref["weights"]==WEIGHTS,
            "tool versions")
    out.mkdir()
    write(out/"config.json",dict(**cfg,packages=pkg,shared=shared,weights=WEIGHTS))
    start = monotonic()
    tool = Instruments(models)
    init = monotonic()-start
    det,pose,used = 0.,0.,0
    for t,q in enumerate(roster):
        clip = q["clip"]
        require(digest(index(cache,clip))==q["receipt"],"receipt changed")
        folder,r = locate(cache,clip,PANEL,q["views"])
        for view,h in enumerate(q["hashes"]):
            i = t*2+view
            j = q["first"]+view
            require(r["files"][f"{j}.rgb"][1]==h,"pixel order")
            im = Image.fromarray(rgb(folder,r,j))
            tick = monotonic()
            raw = tool.detect(im,"person")
            route = select(raw)
            d = monotonic()-tick
            if shared:
                sleep(d*4)
            tick = monotonic()
            joints = tool.joints(im,route["boxes"])
            p = monotonic()-tick
            if shared:
                sleep(p*4)
            row = dict(i=i,sha=h,detections=raw,**route,joints=joints,detector_seconds=d,
                       pose_seconds=p,evidence_verified=False)
            validate(row,i,h)
            write(out/f"{i:03d}.json",row)
            det += d
            pose += p
            used += len(joints)
            if (i+1)%10==0:
                print("observed",i+1,"poses",used,"elapsed",round(monotonic()-start,2),flush=True)
        require(torch.cuda.mem_get_info()[0]>=4*2**30,"free memory")
    stats = dict(images=2*len(roster),poses=used,detector_seconds=det,pose_seconds=pose,
                 init_seconds=init,elapsed=monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"work.json",stats)
    print(stats)
    seal(out,version,parent=SAMPLE)


def recover(panel,path,pin):
    require(receipt(path,pin,code())["parent"]==SAMPLE,"source")
    keys = [h for row in records(panel) for h in row["hashes"]]
    require(len(keys)==len(set(keys))==130,"coverage")
    rows = [json_at(path/f"{i:03d}.json") for i in range(len(keys))]
    for i,h in enumerate(keys):
        validate(rows[i],i,h)
    work = json_at(path/"work.json")
    require(work["poses"]==sum(len(r["joints"]) for r in rows) and work["images"]==len(rows)
            and json_at(path/"config.json")["weights"]==WEIGHTS,"pose work")
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","panel","prior","models","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--shared",action="store_true")
    capture(**vars(p.parse_args()))
