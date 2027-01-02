"""Blind MQ173 image readout from disjoint frozen Depth Pro shards.

python -B scripts/mq173_readout.py RUN PANEL_PIN PILOT_PIN REST_PIN NEW_DIR
Stores raw signed diagnostics, private paired decisions and public coverage.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import seal,load
from mq77_policy import require
from mq150_data import same,array
from mq173_capture import SPLIT, REV, SNAP, ENGINE
from mq173_geometry import METHODS, rankings, decide
from mq173_roster import panel, PIN, PROTOCOL


def code():
    return {k:digest(Path(__file__).with_name("mq173_"+k+".py"))
            for k in ("roster","capture","geometry","readout")}


def restore(tool,x):
    return np.where(tool[:,:,None]!=0,tool[:,:,None],x["fallback"][:,None,:])


def blind(root,pin,pilot,rest,out):
    x=panel(root/"panel",pin)
    summary,trace,tools={},[],[]
    env=None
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
            require(z.shape==(2,*x["size"][i,::-1]) and np.isfinite(f).all() and
                    (f>0).all() and f.shape==(2,),"raster size")
            v=rankings(z,f,x["xy"][i],x["joints"][i],x["old"][i])
            tool=decide(np.array([r["screen"] for r in v]),x["h"][i],x["pol"][i])
            tools.append(tool)
            trace.append(v)
    tools=np.array(tools)
    require(tools.shape==(67,len(METHODS)),"tool panel")
    same(x["accepted"],tools[:,0]!=0)
    answer=restore(tools,x)
    same(answer[:,0],x["votes"])
    screen=np.array([[v["screen"] for v in pair] for pair in trace])
    faces=[[v["facing"] for v in pair] for pair in trace]
    def orientation(s):
        return "missing" if s is None else "front" if s>=.5 else "back" if s<=-.5 else "side"
    bins=np.array([orientation(a) if orientation(a)==orientation(b)
                   else "missing" if None in (a,b) else "mixed" for a,b in faces])
    torso=np.array([t[0]["torso"] for t in trace])
    categories={k:int(sum(bins==k)) for k in ("front","side","back","mixed","missing")}
    cov=dict(n=len(trace),torso=int(torso.sum()),view_bins=categories,shards=summary,
             by_method={k:dict(covered=int(sum(col!=0)),conflict=int(sum(a*b<0)),
                               missing_or_tie=int(sum(a*b==0))) for k,col,(a,b)
                        in zip(METHODS,tools.T,screen.transpose(2,1,0),strict=True)})
    for v in cov["by_method"].values():
        require(sum(v.values())==67,"coverage partition")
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
    require(m["plan"]==digest(PROTOCOL)==PIN and m["code"]==code(),"decision source")
    return array(folder/"predictions.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("pin")
    p.add_argument("pilot")
    p.add_argument("rest")
    p.add_argument("out",type=Path)
    blind(**vars(p.parse_args()))
