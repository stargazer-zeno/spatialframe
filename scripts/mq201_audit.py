"""Rebuild MQ201 coordinates and counts independently. Use RUN PIN MQ198 OUTPUT.json.

Decode raw SimCC knee bins, pair confidence decisions and metric changes from
the sealed measurements. Compare against the stored projections and predictions.
"""
from math import dist
from pathlib import Path
import sys
import numpy as np
from mq198_audit import tally, inference
from mq201_capture import code as captured
from mq201_score import (receipt,table,code,locked,old_score,EVAL,BLIND,METHODS,
                         HEADS,require,same,json_at,dump)


def joints(d,i,m):
    x,y = d["rx"][i,m],d["ry"][i,m]
    peak = (x.max(-1)+y.max(-1))/2
    loc = np.stack([x.argmax(-1),y.argmax(-1)],-1)
    loc[peak<=0] = -1
    xy = d["center"][i,m]+d["scale"][i,m]*(loc/[384,512]-.5)
    err = abs(d["pts"][i,m,13:15]-np.column_stack([xy,peak])).max()
    require(err<.001,"bin decoding")
    pts = []
    for j in (5,6,11,12,13,14,15,16):
        src = j+(1 if j%2 else -1) if m==1 else j
        u,v,r = d["pts"][i,m,src]
        pts.append((3839-u if m==1 else u,v,r))
    return np.asarray(pts),err


def verify(d,a,e,ref):
    worst = 0.
    for i in range(130):
        measured,err = zip(*(joints(d,i,m) for m in range(3)))
        worst = max(worst,*err)
        base = measured[0]
        for m,name in enumerate(METHODS):
            idx = m*130+i
            k = 2 if name=="tight_knees" else 1
            view = measured[k]
            out = base[:,:2].copy()
            for g in range(4):
                sl = slice(2*g,2*g+2)
                ok = all(0<=u<3840 and 0<=v<2160 and r>=.5
                         for pts in (base,view) for u,v,r in pts[sl])
                same(ok,a["gate"][i,k,g])
                if ok and m and (g==2 or name=="all_pairs"):
                    alt = view[sl,:2]
                    out[sl] = alt if name=="flip_only" else (out[sl]+alt)*.5
            same(out,a["xy"][idx])
            valid = [0<=u<3840 and 0<=v<2160 and r>=.5 for u,v,r in base]
            same(valid,a["valid"][idx])
            ok = all(valid) and dist(out[:2].mean(0),out[2:4].mean(0))>=1
            same(ok,a["available"][idx])
            raw = a["values"][idx]
            same(np.where(ok&(abs(raw)>1e-7),np.sign(raw),0),a["pred"][idx])
            both = [sum(dist(out[4+j],ref[i,4+(j^flip)]) for j in (0,1))/2 for flip in (0,1)]
            np.testing.assert_allclose(both[0],e["error"][m,i],rtol=0,atol=1e-9)
            same(both[1]<both[0],e["swap"][m,i])
    return float(worst)


def audit(run,pin,past,out):
    parent = receipt(run/"scored",pin,code())["parent"]
    child = receipt(run/"blind",parent,locked())["parent"]
    receipt(run/"capture",child,captured())
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"history")
    d = table(run/"capture/poses.npz")
    a = table(run/"blind/pred.npz")
    e = table(run/"scored/evaluation.npz")
    target = table(past/"scored/evaluation.npz")
    gap = verify(d,a,e,target["uv"])
    data = json_at(run/"scored/results.json")
    p = a["pred"].reshape(5,65,2,3)
    y = target["y"]
    same(y,np.sign(target["target"][:,:,[0,1,0]]))
    same(e["hit"],(p==y).all(2))
    n = 0
    for key,stats in data["summary"].items():
        ids = list(np.flatnonzero(e[key]))
        for m,name in enumerate(METHODS):
            for j,head in enumerate(HEADS):
                z = stats[name][head]
                t,c = tally(ids,p[m,:,:,j],p[0,:,:,j],y[:,:,j])
                require(all(z[k]==v for k,v in {**t,**c}.items()),"pair counts")
                same(z["changed_views"],int((p[m,ids,:,j]!=p[0,ids,:,j]).sum()))
                n += 1
    delta = e["hit"][1,:,1].astype(int)-e["hit"][0,:,1]
    inference(delta.tolist(),data["summary"]["all"]["knees"]["B"])
    report = dict(max_decode_gap=gap,axes=1560,pose_inputs=650,decisions=int(p.size),
                  comparisons=n,patterns=8192,resamples=10000,discrepancies=0)
    print(report)
    dump(out,report)


if __name__=="__main__":
    run,pin,past,out = sys.argv[1:]
    audit(Path(run),pin,Path(past),Path(out))
