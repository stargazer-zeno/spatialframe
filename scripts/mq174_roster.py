"""Freeze MQ174 from existing training-only detections, with no QA answers.

python -B scripts/mq174_roster.py RUNS NEW_DIR
Write the complete 61-item cohort, an image-only request for the fixed 18,
and overlap and cost counts. Pixel coordinates are already in the full frame.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq30_data import plan
from mq33_inputs import image
from mq77_inputs import load,seal
from mq77_policy import require
from mq79_prepare import parse
from mq135_select import choices
from mq136_select import scopes,project
from mq137_select import history,measure,BEFORE
from mq138_lock import FIELDS
from mq150_data import run,same,sealed,MIRROR,array
from mq169_compat import CAP,find
from mq170_lock import roster
from mq173_roster import panel as prior

PREV="bd3ba16beca11928408ff5a55b6522207c132fe425bbed10059d06bba5668c80"
PIN="2cf1da0588a51f6e244e9b0d2340c41b746ef3ede915995932066e993755d314"
PLAN=Path(__file__).resolve().parents[1]/"reports/mq174_transfer/protocol.md"


def overlap(x,current,old):
    """Use one global row universe for every comparison."""
    def tally(u,v):
        m=np.isin(u,v)
        return dict(rows=int(sum(m)),distinct=len(set(u[m])))
    return {a:{b:{k:tally(x[k][ix],x[k][iy]) for k in ("sha","source","group")}
               for b,iy in old.items()} for a,ix in current.items()}


def prior_indices(root,x):
    base=run(root,"173_rgb")/"panel"
    p=prior(base,PREV)
    scope=load(base/"scope.json")
    all91=np.array([v["i"] for v in scope])
    same([v["j"] for v in scope],np.arange(91))
    same(x["sha"][all91],[r["sha"] for r in load(run(root,"79_axis")/"data/images.json")])
    same(all91[[v["requested"] for v in scope]],p["i"])
    for k in ("ids","sha","group","part","votes"):
        same(x[k][p["i"]],p[k])
    return dict(candidates=all91,requests=p["i"],accepted=p["i"][p["accepted"]])


def freeze(root,out):
    require(digest(PLAN)==PIN,"plan")
    r=run(root,"136_direction")
    d,z=history(run(root,"134_crop"),r)
    x,_,_=roster(root)
    for k in ("ids","sha","group","part","source"):
        same(d[k],x[k])
    _,routes,votes=sealed(run(root,"138_integrated"),MIRROR)
    same(x["votes"],votes["Full"])
    masks=scopes(z)
    take,located,main,extra=(np.flatnonzero(masks[k]) for k in
                             ("direction","located","main","extra"))
    same([len(take),len(located),len(main),len(extra)],[61,27,18,5])
    require(set(main)<=set(located) and not set(main)&set(extra),"scope")
    same(x["kind"]=="projection",masks["extended"])
    same(z["pol"][main],np.ones(len(main)))
    require(Counter(z["category"][main])==dict(board=10,step=8),"categories")
    old=prior_indices(root,x)
    current=dict(all=take,located=located,main=main)
    prior_group=np.isin(x["group"],x["group"][old["candidates"]])
    shared=overlap(x,current,old)
    require(shared["all"]["candidates"]["sha"]["rows"]==0,"image overlap")
    q,_,_,_=plan(run(root,"16_body"))
    lower,_=find(root.glob("*_mq33_full/data"),CAP)
    raw={r["sha"]:r for r in read(lower/"raw.jsonl")}
    require(len(raw)==369,"lower archive")
    requests,points,joints=[],[],[]
    for i in take:
        row=q[x["ids"][i]]
        sha=x["sha"][i]
        require(sha==row["sha"],"identity")
        frame=raw[sha]
        size=frame["boxes"][0][2:]
        question=row["question"]
        axis,pol,cat=parse(question)
        same([axis,pol],[z["axis"][i],z["pol"][i]])
        require(cat==z["category"][i],"question category")
        box,_,people=choices(question,frame,size)
        same([box or -1,people],[z["box"][i],z["people"][i]])
        if not box:
            require(i not in located and i not in main,"unselected person")
            continue
        require(0<box<len(frame["joints"]),"box range")
        pose=frame["joints"][box]
        part=d["part"][i]
        h,low,centers,state=project(pose,size,part)
        same([h,low],[z["mapping"][i],z["low"][i]])
        require(state==z["status"][i],"status")
        if i in located:
            v,_=measure(question,pose,size,part,pol)
            same(v,np.where(h,low,z["height"][i])*pol)
            if v:
                same(votes["Full"][i],[v]*3)
                same(routes["Full"][i]["use"]["boxes"],[box])
        if i not in main:
            continue
        require(h and low and state=="pair" and pol==1 and x["cost"][i,0]==0 and
                x["cost"][i,7]==0,"height baseline")
        req=dict(name=row["name"],sha=row["sha"],size=size)
        require(Path(req["name"]).name==req["name"],"filename")
        image(req).close()
        requests.append(req)
        points.append(dict(i=int(i),centers=centers,mapping=int(h),pol=int(pol)))
        joints.append(np.asarray(pose)[[5,6,11,12]])
    require(requests==load(r/"selected/images.json") and len(requests)==18,"request order")
    pins=load(r/"selected/points.json")
    require(len(pins)==18,"points")
    for item,original in zip(points,pins,strict=True):
        for k,v in item.items():
            same(v,original[k])
    cost={k:dict(zip(FIELDS,x["cost"][ix].sum(0).tolist())) for k,ix in
          dict(current,full=np.arange(609)).items()}
    data={k:x[k][take] for k in ("ids","sha","source","group","part","kind","votes","cost")}
    data.update({k:z[k][take] for k in ("category","box","pol","low","people","status","mapping")})
    data.update(index=take,main=np.searchsorted(take,main),located=masks["located"][take],
                extra=masks["extra"][take],shared=prior_group[take],joints=np.array(joints),
                xy=np.array([p["centers"] for p in points]),size=np.array([r["size"] for r in requests]))
    scope=dict(counts={k:len(v) for k,v in current.items()},overlap=shared,
               kinds=dict(Counter(x["kind"][take])),cost=cost,
               extra=len(extra),groups={k:len(set(x["group"][v])) for k,v in current.items()})
    out.mkdir()
    dump(out/"requests.json",requests)
    dump(out/"scope.json",scope)
    np.savez(out/"panel.npz",**data)
    dump(out/"seal.json",dict(plan=PIN,code=digest(Path(__file__)),sources=[BEFORE,MIRROR,CAP,PREV],
                              files={p.name:digest(p) for p in out.iterdir()}))
    print(scope["counts"],scope["groups"],scope["kinds"])
    print(shared["main"])
    print("requests",digest(out/"requests.json"),"panel",digest(out/"seal.json"))


def panel(folder,pin):
    m=seal(folder,pin)
    require(m["plan"]==digest(PLAN)==PIN and m["code"]==digest(Path(__file__)) and
            m["sources"]==[BEFORE,MIRROR,CAP,PREV],"MQ174 panel")
    return array(folder/"panel.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    freeze(**vars(p.parse_args()))
