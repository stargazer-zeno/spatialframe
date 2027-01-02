"""Blind MQ174 image readout from disjoint frozen Depth Pro shards.

python -B scripts/mq174_readout.py RUN PANEL_PIN PILOT_PIN REST_PIN NEW_DIR
Stores raw signed diagnostics, private paired decisions and public coverage.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import seal,load
from mq77_policy import require
from mq150_data import same,array
from mq174_capture import SPLIT, REV, SNAP, ENGINE
from mq174_policy import METHODS, readout, compose
from mq174_roster import panel, PIN, PLAN


def code():
    return {k:digest(Path(__file__).with_name("mq174_"+k+".py"))
            for k in ("roster","capture","policy","readout")}


def blind(root,pin,pilot,rest,out):
    x=panel(root/"panel",pin)
    summary,trace,tools={},[],[]
    env=None
    main=x["main"]
    for key,sha in (("pilot",pilot),("rest",rest)):
        directory=root/key
        m=seal(directory,sha)
        cfg=m["env"]
        require(m["part"]==key and (env is None or env==cfg) and cfg["code"]==code()["capture"]
                and cfg["engine"]==digest(ENGINE) and cfg["snapshot"]==SNAP and cfg["revision"]==REV
                and cfg["input_digest"]==digest(root/"panel"/"requests.json"),"shard identity")
        env=cfg
        indices=SPLIT[key]
        require(set(m["files"])=={"timings.json",*(f"{i:03}.npz" for i in indices)},"shard scope")
        perf=load(directory/"timings.json")
        times=perf.pop("inference")
        same([r["i"] for r in times],list(indices))
        elapsed=[r["seconds"] for r in times]
        summary[key]=dict(perf,n=len(times),seconds=sum(elapsed),median=float(np.median(elapsed)),
                          saturated=sum(r["boundary_pixels"] for r in times),pixels=sum(r["pixels"] for r in times))
        for i in indices:
            require(i==len(trace),"order")
            a=array(directory/f"{i:03}.npz")
            z,f=a["depth"],a["f"]
            row=main[i]
            require(z.shape==(2,*x["size"][i,::-1]) and np.isfinite(f).all() and
                    (f>0).all() and f.shape==(2,),"raster size")
            v,tool=readout(z,f,x["xy"][i],x["joints"][i],x["category"][row],
                           x["mapping"][row],x["pol"][row])
            same(tool[0],x["low"][row]*x["pol"][row])
            tools.append(tool)
            trace.append(v)
    tools=np.array(tools)
    require(tools.shape==(18,len(METHODS)),"tool panel")
    answer=compose(x["votes"],main,tools)
    same(answer[:,0],x["votes"])
    screen=np.array([[v["screen"] for v in pair] for pair in trace])
    faces=[[v["facing"] for v in pair] for pair in trace]
    def orientation(s):
        return "missing" if s is None else "front" if s>=.5 else "back" if s<=-.5 else "side"
    bins=np.array([orientation(a) if orientation(a)==orientation(b)
                   else "missing" if None in (a,b) else "mixed" for a,b in faces])
    torso=np.array([t[0]["torso"] for t in trace])
    categories={k:int(sum(bins==k)) for k in ("front","side","back","mixed","missing")}
    scope=load(root/"panel/scope.json")
    cov=dict(scope=scope,n=len(trace),torso=int(torso.sum()),view_bins=categories,shards=summary,
             by_method={k:dict(covered=int(sum(col!=0)),conflict=int(sum(a*b<0)),
                               missing_or_tie=int(sum(a*b==0))) for k,col,(a,b)
                        in zip(METHODS,tools.T,screen.transpose(2,1,0),strict=True)})
    for v in cov["by_method"].values():
        require(sum(v.values())==18,"coverage partition")
    cov["joint"]={}
    for key,mask in (("all",np.ones(18,bool)),("step",x["category"][main]=="step"),
                     ("board",x["category"][main]=="board"),("unlinked",~x["shared"][main])):
        common=mask & (tools[:,1]*tools[:,3]!=0)
        disagree=common & (tools[:,1]!=tools[:,3])
        cov["joint"][key]=dict(n=int(sum(mask)),common=int(sum(common)),opposite=int(sum(disagree)),
                               opposite_groups=len(set(x["group"][main[disagree]])))
    out.mkdir()
    dump(out/"coverage.json",cov)
    dump(out/"trace.json",trace)
    np.savez(out/"predictions.npz",tools=tools,answer=answer,bins=bins,torso=torso,
             screen=screen,**x)
    dump(out/"seal.json",dict(plan=PIN,code=code(),panel=pin,pilot=pilot,rest=rest,
                              files={p.name:digest(p) for p in out.iterdir()}))
    print(cov["by_method"],categories)
    print("decision seal",digest(out/"seal.json"))


def frozen(folder,pin):
    m=seal(folder,pin)
    require(m["plan"]==digest(PLAN)==PIN and m["code"]==code(),"decision source")
    return array(folder/"predictions.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pin")
    p.add_argument("pilot")
    p.add_argument("rest")
    p.add_argument("out",type=Path)
    blind(**vars(p.parse_args()))
