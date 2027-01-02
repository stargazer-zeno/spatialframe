"""Independently recount MQ204 from original detections and stored CLIP outputs.

python -B scripts/mq204_audit.py RUN SCORE_PIN MQ203 MQ200 MQ198 NEW_JSON
Checks all choices, endpoint hits, paired tests, and within-view differences.
"""
from pathlib import Path
from math import dist
import sys
import numpy as np
from mq189_measure import JOINTS
from mq190_audit import extremum
from mq198_audit import inference,tally
from mq200_lock import poses
from mq203_lock import code as actor,ACTORS
from mq204_score import (receipt,code,locked,table,require,old_score,EVAL,BLIND,previous,
                         VISIBLE,dump,json_at,same,HEADS)
from mq204_stats import PAIRS,ROUTES,MEASURES


def recount(row,ref,scores):
    x,y = (ref[2]+ref[3])/2
    cover,errors,eligible = [],{},[]
    areas,central,action = {},{},{}
    for k,(a,b,c,d) in enumerate(row["boxes"][1:],1):
        if a<=x<c and b<=y<d:
            cover.append(k)
        areas[k] = -(c-a)*(d-b)
        central[k] = dist(((a+c)/2,(b+d)/2),(1920,1080))
        action[k] = -(scores[k-1,0]-scores[k-1,1])
        pts = [row["joints"][k][j] for j in JOINTS]
        if all(0<=u<3840 and 0<=v<2160 and f>=.5 for u,v,f in pts):
            errors[k] = sum(dist(pt[:2],g) for pt,g in zip(pts,ref,strict=True))/8
            s = [(pts[0][j]+pts[1][j])/2 for j in (0,1)]
            h = [(pts[2][j]+pts[3][j])/2 for j in (0,1)]
            if dist(s,h)>=1:
                eligible.append(k)
    nearest = extremum(errors)
    match = nearest if cover==[nearest] and row["info"]["people"]<=8 else None
    pool = lambda q: extremum({j:q[j] for j in eligible})
    biggest = pool(areas)
    ids = [pool(central),biggest,pool(action) or biggest]
    return ids,match,eligible


def verify(run,rows,candidates,ev,a,e,report):
    count = cursor = 0
    margins = []
    for v,row in enumerate(rows):
        n = len(row["boxes"])-1
        ids,match,eligible = recount(row,ev["uv"][v],candidates["logits"][count:count+n])
        same(e["refs"][v],match or 0)
        same(a["eligible"][v],len(eligible))
        same(a["valid"][count:count+n],[j in eligible for j in range(1,n+1)])
        z = table(run/"capture"/f"{v:03d}.npz")["logits"]
        measures = {}
        for i,j in enumerate(eligible):
            x,y,_ = candidates["logits"][count+j-1]
            sub = z[4*i:4*i+4]
            same(a["masked"][cursor],sub)
            near,far,left,right = (u-w for u,w,_ in sub)
            measures[j] = [x-y,near,far,x-y-near,x-y-far,(x-y-near)-(x-y-far),right-left]
            cursor += 1
        for k in (5,6,1,2):
            ids.append(extremum({j:-m[k] for j,m in measures.items()}) or ids[1])
        if match in measures and len(eligible)>1:
            margins.append([val-sum(m[k] for j,m in measures.items() if j!=match)/(len(eligible)-1)
                            for k,val in enumerate(measures[match])])
        same(a["ids"][:,v],ids)
        same(e["flags"][:,v],[0 if not match else 1 if k==match else -1 for k in ids])
        for k,j in enumerate(ids):
            require(j in eligible,"eligible")
            raw = candidates["raw"][count+j-1]
            same(a["pred"][k,v],[int(t>1e-7)-int(t< -1e-7) for t in raw])
        count += n
    same([count,cursor,len(margins)],[381,330,report["coverage"]["included"]])
    for k,name in enumerate(MEASURES):
        vals = [r[k] for r in margins]
        u = report["measures"][name]
        same([sum(v>0 for v in vals),sum(v<0 for v in vals)],[u["win"],u["lose"]])
        np.testing.assert_allclose(sum(vals)/len(vals),u["delta"],atol=1e-10)
    return len(margins)


def check(a,e,r):
    y = e["y"]
    z = a["pred"].reshape(7,65,2,3)
    hit = np.all(z==y,axis=2)
    linked = e["flags"].reshape(7,65,2).min(2)==1
    both = hit&linked[:,:,None]
    same(e["hit"],hit)
    same(e["bound"],both)
    for k,name in enumerate(ROUTES):
        row = r["table"][name]
        f = e["flags"][k]
        loc = row["location"]
        same([loc[key] for key in ("aligned","conflict","unknown","both")],
             [(f==1).sum(),(f==-1).sum(),(f==0).sum(),linked[k].sum()])
        for j,head in enumerate(HEADS):
            same(row["heads"][head]["bound"],both[k,:,j].sum())
            same(row["heads"][head]["person"],hit[k,:,j].reshape(13,5).sum(1))
    for name,(k,b) in PAIRS.items():
        m = r["comparisons"][name]
        for j,head in enumerate(HEADS):
            t,d = tally(range(65),z[k,:,:,j],z[b,:,:,j],y[:,:,j])
            require(all(m["heads"][head][key]==v for key,v in {**t,**d}.items()),"transition")
            require(all(r["table"][ROUTES[k]]["heads"][head][key]==v for key,v in t.items()),
                    "route totals")
        pairs = list(zip(e["flags"][b],e["flags"][k],strict=True))
        same(m["selection"]["repaired"],pairs.count((-1,1)))
        same(m["selection"]["lost"],pairs.count((1,-1)))
        same(m["selection"]["changed"],(a["ids"][b]!=a["ids"][k]).sum())
        q = m["heads"]["B"]["bound_change"]
        same([q["gain"],q["loss"]],[(both[k,:,1]&~both[b,:,1]).sum(),
                                    (both[b,:,1]&~both[k,:,1]).sum()])
    for arr,k,key in ((both[:,:,1],0,"main"),(hit[:,:,1],0,"direction"),
                      (linked,0,"location"),(both[:,:,1],4,"control")):
        diff = arr[3].astype(int)-arr[k]
        same(diff.reshape(13,5).sum(1),r[key]["person"])
        inference(diff.tolist(),r[key])


def audit(run,pin,visible,before,past,out):
    pp = receipt(run/"scored",pin,code())["parent"]
    cp = receipt(run/"blind",pp,locked())["parent"]
    require(receipt(run/"capture",cp,previous())["parent"]==VISIBLE,"capture")
    require(receipt(visible/"blind",VISIBLE,actor())["parent"]==ACTORS,"candidates")
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"labels")
    a = table(run/"blind/selected.npz")
    e = table(run/"scored/evaluation.npz")
    ev = table(past/"scored/evaluation.npz")
    same(e["y"],ev["y"])
    r = json_at(run/"scored/results.json")
    n = verify(run,poses(past),table(before/"blind/pred.npz"),ev,a,e,r["evidence"])
    check(a,e,r)
    result = dict(candidates=int(a["counts"].sum()),choices=int(a["ids"].size),
                  measurements=int(a["masked"].size//3),contrasts=n*len(MEASURES),
                  predictions=int(a["pred"].size),paired_comparisons=len(PAIRS)*3,
                  resampled_comparisons=4,discrepancies=0)
    dump(out,result)
    print(result)


if __name__=="__main__":
    run,pin,*args = sys.argv[1:]
    audit(Path(run),pin,*map(Path,args))
