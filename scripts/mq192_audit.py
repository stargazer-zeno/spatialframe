"""Scalar replay of directions, outcomes and coupling, plus exploratory support changes.

python -B scripts/mq192_audit.py MEASURE BLIND SCORED SCORE_PIN NEW_JSON
Recounts every group from sealed arrays. No fitting or new prediction.
"""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np
from mq192_score import code as scored_code, locked, measured, receipt, array, same, json_at
from mq192_measure import write, SENSORS, require


def scalar(values):
    if any(not 1e-4<z<1e4 for z in values):
        return 0
    if len(values)==2:
        slope = values[1]-values[0]
    else:
        slope = median(8*(1/values[i]-1/values[j])/(j-i)
                       for i,j in combinations(range(7),2))
    return int(slope>1e-12)-int(slope< -1e-12)


def redo(w):
    observed = np.empty_like(w["raw"])
    for k,i,j,l,f in np.ndindex(observed.shape):
        n = 2 if k<3 else 7
        observed[k,i,j,l,f] = scalar(w["depth"][k,i,j,l,:n,f].tolist())
    same(observed,w["raw"])
    mask = observed[...,0]*observed[...,1]==1
    s = observed[...,0]*mask
    same(w["stable"],s)
    parts = list(s)
    for i in [0,1,2,4,5]:
        parts.extend((s[i]*mask[3],s[3]*mask[i]))
    parts.extend(s*np.logical_and.reduce(mask))
    return np.asarray(parts)


def countpair(h,v,i,j):
    a = set(np.flatnonzero(h[i]))
    b = set(np.flatnonzero(h[j]))
    c = set(np.flatnonzero(v[i]))&set(np.flatnonzero(v[j]))
    return [len(a),len(b),len(b-a),len(a-b),len(c),len(a&c),len(b&c)]


def diagnose(s,t):
    tally = {"equal":[0,0,0],"opposite":[0,0,0]}
    c = err = miss = 0
    for (x,y),(u,v) in zip(s,t,strict=True):
        for a,b in ((x,u),(y,v)):
            if a==b:
                c += 1
            elif a==0:
                miss += 1
            else:
                err += 1
        r = tally["equal" if u==v else "opposite"]
        if x!=0 and y!=0:
            r[0] += 1
            r[1] += int(x!=u and y!=v)
            r[2] += int(x==y)
    return [c,err,miss],tally


def partitions(s0,s1,h0,h1):
    """Exploratory split on any mask change and any flip at common positions."""
    m = (s0==0)!=(s1==0)
    f = s0*s1<0
    key = m.reshape(len(h0),4).any(1).astype(int)+2*f.reshape(len(h0),4).any(1)
    return [[int(z.sum()) for z in (key==j,(key==j)&~h0&h1,(key==j)&h0&~h1)] for j in range(4)]


def group(p,s,t,m,g,a):
    ix = np.flatnonzero(m)
    views = np.sort(np.r_[ix*2,ix*2+1])
    py = p[:,views,2]
    y = t["y"][views,2]
    pc = p[0,views,0]
    yc = t["y"][views,0]
    choices = np.vstack([py,pc])
    one = choices==np.vstack([np.tile(y,(22,1)),yc])
    h = one[:,::2]&one[:,1::2]
    v = choices[:,::2]*choices[:,1::2]!=0
    same([len(ix),h[-1].sum(),v[-1].sum(),one[-1].sum()],
         [g["n"],g["C"],g["C_both"],g["C_single"]])
    for z,b,c in ((h,"D","common"),(v,"both","common_both")):
        same(z[:6].sum(1),g[b])
        same(z[16:22].sum(1),g[c])
    same(one[:6].sum(1),g["single"])
    same(countpair(h,v,22,3),g["over_C"])
    truth = t["truth"][views]
    for key,sign in (("equal",1),("opposite",-1)):
        same((truth[:,0]*truth[:,1]==sign).sum(),a[key]["views"])
    values = s[:,views]
    for i in range(6):
        legs,tally = diagnose(values[i],truth)
        same(legs,a["legs"][i])
        for k,vv in tally.items():
            same(vv,a[k]["rows"][i])
    details = []
    for j,k in enumerate((0,1,2,4,5)):
        same(countpair(h,v,k,3),g["actual"][j])
        same(countpair(h,v,6+2*j,7+2*j),g["matched"][j])
        old,new = values[k],values[3]
        valid = (old!=0)&(new!=0)
        same([(old!=0).sum()-valid.sum(),(new!=0).sum()-valid.sum(),valid.sum(),
              (valid&(old!=new)&(new==truth)).sum(),(valid&(old!=new)&(old==truth)).sum()],
             a["transition"][j])
        rows = partitions(old,new,h[k],h[3])
        same(np.sum(rows,axis=0),[len(ix),*g["actual"][j][2:4]])
        details.append(rows)
    return details


def audit(measure,blind,scored,pin,out):
    a = receipt(scored,pin,scored_code())
    b = receipt(blind,a["parent"],locked())
    receipt(measure,b["parent"],measured())
    w = array(measure/"observations.npz")
    p = array(blind/"blind.npz")
    s = redo(w)
    same(s,p["bits"])
    t = array(scored/"evaluation.npz")
    same(t["clip"],w["clip"])
    r = json_at(scored/"results.json")["routes"]
    extras = {}
    n = 0
    for i,name in enumerate(SENSORS):
        masks = {"all":t["clip"]>=0,"p0":t["clip"]<30,"p1":t["clip"]>=30,
                 "reverse":t["reverse"],"same":t["same"],"other":~(t["reverse"]|t["same"])}
        if i:
            for key in ("aligned","uncertain","conflict"):
                masks[key] = t[name+"_"+key]
            masks["not_aligned"] = masks["uncertain"]|masks["conflict"]
            for key in ("aligned","not_aligned"):
                masks["reverse_"+key] = masks[key]&t["reverse"]
        route = r[name]
        require(set(route["groups"])==set(masks),"strata")
        extra = {}
        for key,m in masks.items():
            changes = group(p["pred"][:,i],s[:,i],t,m,route["groups"][key],route["local"][key])
            if key in ("all","reverse"):
                extra[key] = changes
                hit = (p["pred"][:6,i]==t["y"])
                same((hit[:,::2]&hit[:,1::2])[:,m].sum(1),route["heads"][key])
            n += 1
        extras[name] = extra
        for clip in np.unique(t["clip"]):
            m = t["clip"]==clip
            q = p["pred"][:6,i,m.repeat(2)]==t["y"][m.repeat(2)]
            h = q[:,::2]&q[:,1::2]
            rows = [int(m.sum()),int(h[0,:,0].sum()),*h[:,:,2].sum(1)]
            for v in (h[0,:,0],h[0,:,2]):
                rows.extend(((h[3,:,2]&~v).sum(),(~h[3,:,2]&v).sum()))
            same(rows,route["clips"][str(clip)])
    require(not out.exists(),"new check path")
    meta = dict(parent=pin,raw=int(w["raw"].size),pairs=int(s.shape[2]//2),
                groups=n,clip_groups=5*11,controls=[0,1,2,4,5],candidate=3,
                partition=["unchanged","support_only","flip_only","both"],
                fields=["times","gain","loss"],posthoc=extras)
    write(out,meta)
    print("raw",meta["raw"],"groups",n,"clips",meta["clip_groups"])
    print("largest inside vs line",extras["largest"]["all"][2])


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("measure","blind","scored","pin","out"):
        parser.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(parser.parse_args()))
