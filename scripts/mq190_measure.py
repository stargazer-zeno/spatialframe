"""Read each original pair of depth maps once, then sample only predicted joints.

python -B scripts/mq190_measure.py STREAM CACHE STORE RGB PREVIOUS CAPTURE PIN OUT
No target signs or projected locations are used for automatic measurements.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from mq180_data import prepare
from mq188_capture import (OLD, PILOT, first_code, second_code, validate, code as depth_code,
                           array, history, receipt, sources, digest, same, require, write)
from mq188_lock import phase_receipt
from mq188_media import json_at
from mq189_capture import PANEL, seal
from mq189_measure import selected, sample, MAPS
from mq190_capture import code as pose, recover, ROUTES
from mq190_rgb import COUNTS

SIZES = COUNTS+(8,8)


def code():
    return pose()+depth_code()+[MAPS]+sources("188_lock","189_measure","190_measure")


def metadata(d,pin,version,n):
    require(digest(d/"seal.json")==pin,"depth seal")
    r = json_at(d/"seal.json")
    require(r["code"]==version,"depth version")
    files = r["files"]
    require(set(files)=={"config.json","trace.npz","work.json"}|{f"pair{j}.npz" for j in range(n)},
            "depth files")
    for name in ("config.json","trace.npz","work.json"):
        require(digest(d/name)==files[name],"depth parameters")
    return r


def maps(root,cache,store):
    meta = phase_receipt(store,"pilot",MAPS,PILOT,depth_code())
    require(meta["panel"]==PANEL,"panel")
    first,second = [history(root,k[0]) for k in OLD]
    previous = receipt(second/"capture",OLD[1][2],second_code())
    require(previous["parent"]==OLD[1][1],"depth source")
    ledger = json_at(second/"capture/clips.json")
    for i,n in zip(PILOT,SIZES,strict=True):
        d,r = validate(store,cache,PANEL,i,n)
        if i==0:
            d = first/"capture"
            r = metadata(d,OLD[0][2],first_code(),n)
            require(r["parent"]==OLD[0][1],"first clip")
            pins = r["files"]
        elif i<=8:
            row = ledger[str(i)]
            name = row["name"]
            require(Path(name).name==name and name.startswith(f"clip{i}.a"),"source name")
            d = second/"capture-clips"/name
            r = metadata(d,row["pin"],second_code(),n)
            require(r["images"]==n and r["clip"]==i and r["key"]==previous["key"],"clip")
            pins = r["files"]
        else:
            pins = {name:v[1] for name,v in r["files"].items()}
        for j in range(n):
            name = f"pair{j}.npz"
            b = (d/name).read_bytes()
            require(sha256(b).hexdigest()==pins[name],"map mismatch")
            a = array(BytesIO(b))
            z = a["depth"]
            require(z.shape==(2,2160,3840) and z.dtype==np.float32 and a["f"].shape==(2,)
                    and np.isfinite(a["f"]).all() and (a["f"]>0).all(),"depth size")
            yield i,j,z
        print("measured clip",i,n,flush=True)


def build(stream,cache,store,rgb,previous,capture,pin,out):
    import torch
    torch.set_num_threads(1)
    version = code()
    rows = recover(cache,rgb,previous,capture,pin)
    uv,ok = map(np.stack,zip(*(selected(rows,k) for k in ROUTES)))
    x,good,_,_ = prepare(uv,ok)
    traces,clips = [],[]
    for i,j,z in maps(stream.parent,cache,store):
        m = len(traces)
        require(j==clips.count(i),"within-clip view order")
        clips.append(i)
        traces.append([sample(torch,z,u[m,4:],v[m,4:]) for u,v in zip(uv,ok,strict=True)])
    same(clips,np.repeat(PILOT,SIZES))
    data = {k:np.stack([[t[j][k] for t in traces] for j in range(len(ROUTES))])
            for k in traces[0][0]}
    out.mkdir()
    np.savez(out/"observations.npz",uv=uv,joint_ok=ok,x=x,good=good,clip=np.asarray(clips),**data)
    summary = dict(routes=ROUTES,views=len(rows),new=120,reused=16,depth_images=len(rows)*2,
                   new_depth_calls=0,counts=SIZES,clips=PILOT,joint_counts=ok.sum(1).tolist(),
                   complete=good.sum(1).tolist(),windows=[22,11],receipts_checked=len(rows),
                   median_checks=int(ok[:,:,4:].sum()*4),torch=torch.__version__,numpy=np.__version__)
    write(out/"support.json",summary)
    print("complete",summary["complete"])
    seal(out,version,parent=pin)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("stream","cache","store","rgb","previous","capture","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    build(**vars(p.parse_args()))
