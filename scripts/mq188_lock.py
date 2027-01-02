"""Validate measurements and freeze blind single-view predictions without target signs.

python -B scripts/mq188_lock.py RUN PANEL_PIN BANK_PIN CACHE STORE PHASE CAPTURE_PIN OUT
A sealed per-clip result can be reused by full scoring after input and code checks.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import numpy as np

from mq183_check import reference
from mq188_bank import read, lookup, code as bank_code
from mq188_capture import (code as capture_code, compare, scope, validate, digest, indices,
                           read_panel, Path, SIZE, array, sources, write, require)
from mq188_media import index, json_at, resume, attempt, finish, locate


def code():
    return bank_code()+capture_code()+sources("188_lock")


def verify_clip(d,r,uv):
    path = d/"trace.npz"
    require(digest(path)==r["files"]["trace.npz"][1],"trace changed")
    a = array(path)
    n = len(uv)
    require(a["stable"].shape==(n,2,4) and a["signs"].shape==(n,2,2,4),"coverage")
    if r["clip"]>=9:
        for j,xy in enumerate(uv):
            name = f"pair{j}.npz"
            b = (d/name).read_bytes()
            require(sha256(b).hexdigest()==r["files"][name][1],"raster digest")
            data = array(BytesIO(b))
            require(data["depth"].shape==(2,SIZE[1],SIZE[0]) and data["f"].shape==(2,) and
                    np.isfinite(data["f"]).all() and (data["f"]>0).all(),"native maps")
            ref = reference(data["depth"],xy[4:8])[0]
            compare({k:v[:2] for k,v in ref.items()},{k:v[j] for k,v in a.items()})
        for name in ("config.json","work.json"):
            require(digest(d/name)==r["files"][name][1],"capture metadata")
    return a


def phase_receipt(folder,phase,pin,order,version):
    path = folder/f"{phase}.json"
    require(digest(path)==pin,"phase pin")
    r = json_at(path)
    require(r["code"]==version and r["phase"]==phase and
            r["clips"]=={str(i):digest(index(folder,i)) for i in order},"phase input")
    return r


def lock(run,pin,bank,cache,store,phase,gpu,out):
    data = read_panel(run/"panel",pin)
    table = read(run/"bank",bank,pin)
    order = scope(run,cache,pin,phase)
    meta = phase_receipt(store,phase,gpu,order,capture_code())
    require(meta["panel"]==pin,"capture panel")
    out.mkdir(exist_ok=True)
    views = 0
    for i in order:
        _,m = indices(data,i)
        n = int(m.sum())
        views += n
        key = dict(code=code(),bank=bank,panel=pin,source=meta["clips"][str(i)])
        locate(cache,i,pin,n)
        d,r = validate(store,cache,pin,i,n)
        if resume(out,i,key,n,True) is not None:
            print("reused",i,n,flush=True)
            continue
        trace = verify_clip(d,r,data["uv"][m])
        w,z = trace["stable"],trace["signs"]
        margins = lookup(table[m],w[:,0,:2])
        original = lookup(table[m],z[:,0,0,:2])
        k = attempt(out,i)
        np.savez(k/"pred.npz",margin=margins,original=original[:,2],windows=w,z=z)
        finish(k,i,n,key)
        print("locked",i,n,flush=True)
    require(views==meta["views"],"phase coverage")
    record = dict(phase=phase,code=code(),panel=pin,bank=bank,parent=gpu,views=views,
                  clips={str(i):digest(index(out,i)) for i in order})
    dest = out/f"{phase}.json"
    if not dest.exists():
        write(dest,record)
    require(json_at(dest)==record,"lock diverged")
    print("blind",digest(dest),"images",views,"clips",len(order))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run","pin","bank","cache","store","phase","gpu","out"):
        p.add_argument(k,type=str if k in ("pin","bank","phase","gpu") else Path)
    lock(**vars(p.parse_args()))
