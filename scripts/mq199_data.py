"""Construct the MQ199 interventions from sealed automatic detections.

python -B scripts/mq199_data.py MQ198 NEW_PANEL
No target direction is loaded. Projections determine diagnostic interventions.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq180_data import prepare, digest, dump, receipt, require, same
from mq188_media import json_at
from mq189_capture import seal
from mq189_measure import selected, points
from mq190_stats import assignment, membership, groups
from mq193_fit import sources
from mq198_lock import code as locked, recover, ROUTES
from mq198_score import code as scored

PLAN = Path(__file__).resolve().parents[1]/"reports/mq199_groups/protocol.md"
PIN = "6b7b6328f95e0af75978c77296aab9de6e3629f3521fe92be23b8ec7939c0c7e"
EVAL = "2fabddaebfea95f8955f7a0ee415c96256f388e3c78dc83a01df3cdb2ece075b"
BLIND = "98a92137e0b9aab01600066d3d30e0082edfa75a21a5bfb5aed1031e1b559382"
J = ROUTES.index("largest")
BITS = np.array([1,1,1,1,2,2,4,4])


def code():
    require(digest(PLAN)==PIN,"protocol")
    return scored()+[EVAL,BLIND,PIN]+sources("199_data")


def inputs(past):
    require(receipt(past/"scored",EVAL,scored())["parent"]==BLIND,"evaluation")
    parent = receipt(past/"blind",BLIND,locked())["parent"]
    rows = recover(past/"panel",past/"capture",parent)
    with np.load(past/"scored/evaluation.npz",allow_pickle=False) as z:
        ref,flags = z["uv"],z["flags"][J]
    with np.load(past/"blind/votes.npz",allow_pickle=False) as z:
        uv,valid = selected(rows,"largest")
        same(uv,z["uv"][J])
        same(valid,z["joint_ok"][J])
        x,v,_,_ = prepare(uv,valid)
        same(z["x"][J],x)
        same(z["good"][J],v)
        h = z["subject"]
    same(h,np.repeat(np.arange(13),10))
    return rows,uv,valid,ref,flags,h


def pick(row,reference):
    m = assignment(row,reference)
    choice = row["choices"]["largest"][0]
    flag = membership(m,choice)
    idx = m["consensus"] if flag==-1 else choice
    return flag,choice,idx


def blend(uv,ref,bit):
    require(0<=bit<=7 and uv.shape==ref.shape and uv.shape[-2:]==(8,2),"joint layout")
    return np.where(((BITS&bit)>0)[:,None],ref,uv)


def make(past,out):
    version = code()
    rows,uv,ok,ref,flags,h = inputs(past)
    choices = np.array([pick(r,q) for r,q in zip(rows,ref,strict=True)],int)
    same(choices[:,0],flags)
    conflict = np.flatnonzero(flags<0)
    same(choices[:,1]!=choices[:,2],flags<0)
    g = groups(flags)
    same([int(g[k].sum()) for k in ("aligned","conflict","uncertain")],[42,21,2])
    keep = np.flatnonzero(g["aligned"].repeat(2))
    require(ok[keep].all() and len(conflict)==24,"coverage")
    alt,usable = map(np.stack,zip(*(points(rows[i]["joints"][choices[i,2]]) for i in conflict)))
    require(usable.all(),"complete consensus poses")
    # Layout is original views, replaced views only, then seven nonempty aligned subsets.
    src = np.concatenate([np.arange(130),conflict,np.tile(keep,7)])
    xy = np.concatenate([uv,alt]+[blend(uv[keep],ref[keep],j) for j in range(1,8)])
    valid = np.concatenate([ok,np.ones((len(src)-len(ok),8),bool)])
    x,available,_,_ = prepare(xy,valid)
    require(available[130:].all() and available[keep].all(),"invalid intervention")
    auto = np.arange(130)
    fixed = auto.copy()
    fixed[conflict] = 130+np.arange(len(conflict))
    grid = np.vstack([keep,np.arange(154,len(src)).reshape(7,-1)])
    same(src[fixed],auto)
    same(src[grid],np.tile(keep,(8,1)))
    same(xy[grid[-1]],ref[keep])
    same(available[:130].sum(),128)
    check = json_at(past/"scored/results.json")
    same(check["location"]["largest"]["aligned"]["performance"]["n"],42)
    meta = dict(times=65,subjects=13,views=130,original_valid=128,changed=len(conflict),
                changed_both=int(((flags<0).reshape(65,2).all(1)).sum()),
                conflict=21,uncertain=2,aligned=42,combinations=8,
                recombined=7*len(keep),total=len(src))
    out.mkdir()
    np.savez(out/"panel.npz",xy=xy,valid=valid,x=x,available=available,src=src,h=h[src],
             fixed=fixed,grid=grid,choices=choices)
    dump(out/"support.json",meta)
    print(meta)
    seal(out,version,parent=EVAL)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("past",type=Path)
    cli.add_argument("out",type=Path)
    make(**vars(cli.parse_args()))
