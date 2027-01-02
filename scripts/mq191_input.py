"""Join only locked observations and prediction anchors for a two-radius replay.

python -B scripts/mq191_input.py STREAM GPU LOCKS MQ190 NEW_DIR
The separate reference reader also supports a sealed MQ188 full phase.
"""
import argparse
from pathlib import Path

import numpy as np
from mq180_data import sign
from mq188_data import (ALL, PILOT, indices, read_panel, same, digest, require, sources,
                        array, receipt, write)
from mq188_media import resume
from mq188_bank import read, lookup
from mq188_lock import phase_receipt, code as lock_code
from mq188_capture import code as depth_code
from mq189_capture import PANEL, seal
from mq190_lock import code as automatic, measured, ROUTES, NAMES

PLAN = Path(__file__).resolve().parents[1]/"reports/mq191_factors/protocol.md"
PIN = "d217846bda25a991914164e204abb15947e3a01ff05b2f7d6b0216254b0afbde"
BANK = "7d8edd9b9b1499127c3f62a6f4e1dc2d2d44c819b7c7f355fddbc7830983e28b"
LOCK = "ba206c9e566ba5febf32ef5b9ef2536218130c0ddc7ce1bb500c5da52eb2f1b2"
MEASURE = "45d5c5c88dffa1e5b4140bc0eeaae49c23a7861c8609d97ec32c68555d50ffb9"
AUTO = "1b74c2e25cd6e79f6f0301cfd9b952b1922109e25f1d696d806df661917c9985"
SENSORS = ("reference",)+ROUTES
FACTORS = ("lost","added","flip")


def code():
    require(digest(PLAN)==PIN,"protocol")
    return [PIN,BANK,LOCK,MEASURE,AUTO]+lock_code()+automatic()+sources("191_input")


def consensus(z):
    require(z.shape[-2:]==(2,4) and np.isin(z,[-1,0,1]).all(),"sign domain")
    u,v = z[...,0,:],z[...,1,:]
    return np.where(u*v==1,u,0).astype(int)


def arms(a,b):
    """Change one non-overlapping category at a time, independently for each leg."""
    require(a.shape==b.shape and a.shape[-1]==2 and np.isin(a,[-1,0,1]).all()
            and np.isin(b,[-1,0,1]).all(),"ternary endpoints")
    lost = (a!=0)&(b==0)
    added = (a==0)&(b!=0)
    flipped = a*b<0
    same(lost.astype(int)+added+flipped,(a!=b).astype(int))
    kind = lost.astype(int)+2*added+4*flipped
    values = np.stack([np.where((kind&j)!=0,b,a) for j in range(8)])
    same(values[0],a)
    same(values[7],b)
    shared = (a!=0)&(b!=0)
    same(values[1],a*shared)
    same(values[5],b*shared)
    return values


def reference(stream,gpu,locks,phase,pin):
    require(phase=="full" or (phase=="pilot" and pin==LOCK),"phase")
    order = ALL if phase=="full" else PILOT
    record = phase_receipt(locks,phase,pin,order,lock_code())
    require(record["panel"]==PANEL and record["bank"]==BANK,"model")
    acq = phase_receipt(gpu,phase,record["parent"],order,depth_code())
    require(acq["panel"]==PANEL and acq["views"]==record["views"],"depth inputs")
    data = read_panel(stream/"panel",PANEL)
    m = np.isin(data["clip"],order)
    same(np.unique(data["clip"][m]),order)
    table = read(stream/"bank",BANK,PANEL)[m.repeat(2)]
    ledger = []
    for i in order:
        _,t = indices(data,i)
        key = dict(code=lock_code(),bank=BANK,panel=PANEL,source=acq["clips"][str(i)])
        folder,_ = resume(locks,i,key,int(t.sum()),True)
        ledger.append(array(folder/"pred.npz"))
    n = len(table)
    require(record["views"]==n==(3628 if phase=="full" else 136),"views")
    a = {k:np.concatenate([r[k] for r in ledger]) for k in ("margin","windows","z")}
    same(consensus(a["z"]),a["windows"])
    bits = arms(a["windows"][:,0,:2],a["windows"][:,1,:2])
    scores = np.stack([lookup(table,b) for b in bits])
    same(scores[0],a["margin"])
    same(data["clip"][m]//30,data["subject"][m])
    return dict(x=data["x"][m.repeat(2)],good=np.ones(n,bool),clip=data["clip"][m],
                rows=data["rows"][m],raw=a["z"],stable=a["windows"],table=scores)


def prepare(stream,gpu,locks,previous,out):
    version = code()
    r = reference(stream,gpu,locks,"pilot",LOCK)
    receipt(previous/"measure",MEASURE,measured())
    require(receipt(previous/"blind",AUTO,automatic())["parent"]==MEASURE,"measure")
    b = array(previous/"blind/blind.npz")
    with np.load(previous/"measure/observations.npz",allow_pickle=False) as f:
        a = {k:f[k] for k in ("x","good","clip","stable","signs")}
    same(a["clip"],r["clip"].repeat(2))
    same(np.bincount(a["clip"]//30),[120,16])
    raw = np.concatenate([r["raw"][None],a["signs"]],0)
    stable = consensus(raw)
    same(stable[1:],a["stable"])
    x = np.concatenate([r["x"][None],a["x"]])
    good = np.concatenate([r["good"][None],a["good"]])
    require(raw.shape==(5,136,2,2,4) and x.shape==(5,136,16) and good.shape==(5,136)
            and good.dtype==bool and np.isfinite(x).all(),"layout")
    bits = arms(stable[:,:,0,:2],stable[:,:,1,:2])
    same(stable[1:,:,:,2].transpose(0,2,1),b["pred"][...,8])
    same(sign(b["margin"])*good[1:,None,:,None],b["pred"][...,:8])
    out.mkdir()
    np.savez(out/"sensors.npz",x=x,good=good,clip=r["clip"],rows=r["rows"],raw=raw,stable=stable)
    np.savez(out/"anchors.npz",table=r["table"],margin=b["margin"],pred=b["pred"])
    summary = dict(routes=SENSORS,views=136,times=68,clips=PILOT,heads=NAMES,
                   valid=good.sum(-1).tolist(),radii=[22,11],factors=FACTORS,
                   nonzero=(bits!=0).sum((2,3)).T.tolist(),phase="pilot")
    write(out/"support.json",summary)
    print(summary)
    seal(out,version)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("stream","gpu","locks","previous","out"):
        cli.add_argument(key,type=Path)
    prepare(**vars(cli.parse_args()))
