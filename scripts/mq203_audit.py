"""Independent MQ203 recount from original boxes, keypoints and stored scores.

python -B scripts/mq203_audit.py RUN SCORE_PIN MQ200 MQ198 NEW_JSON
Use scalar comparisons and explicit indexing. Verify all policies and the paired test.
"""
from pathlib import Path
from math import dist
import sys
import numpy as np
from mq189_measure import JOINTS
from mq190_audit import extremum
from mq198_audit import inference,tally
from mq200_lock import code as previous,poses
from mq203_lock import ROUTES,VISUAL
from mq203_score import (receipt,code,locked,table,require,old_score,EVAL,BLIND,ACTORS,
                         dump,json_at,same,HEADS)
from mq203_stats import PAIRS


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
    ids = []
    for pool in (list(areas),eligible):
        largest,motion,center = (extremum({j:q[j] for j in pool}) for q in (areas,action,central))
        ids.extend([largest or 0,motion or largest or 0,center or 0])
    flags = [0 if not k or match is None else 1 if k==match else -1 for k in ids]
    return ids,flags,eligible


def verify(rows,candidates,ev,a,e):
    count = 0
    for v,row in enumerate(rows):
        n = len(row["boxes"])-1
        ids,flags,eligible = recount(row,ev["uv"][v],candidates["logits"][count:count+n])
        same(a["ids"][:,v],ids)
        same(e["flags"][:,v],flags)
        same(a["eligible"][v],len(eligible))
        same(candidates["valid"][count:count+n],[j in eligible for j in range(1,n+1)])
        for k,j in enumerate(ids):
            same(a["valid"][k,v],j in eligible)
            if j in eligible:
                raw = candidates["raw"][count+j-1]
                sign = [int(t>1e-7)-int(t< -1e-7) for t in raw]
            else:
                sign = [0,0,0]
            same(a["pred"][k,v],sign)
        count += n
    same(count,381)


def check(a,e,r):
    y = e["y"]
    z = a["pred"].reshape(6,65,2,3)
    hit = np.all(z==y,axis=2)
    linked = e["flags"].reshape(6,65,2).min(2)==1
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
    b = hit[:,:,1].astype(int)
    delta = b[4]-b[3]
    for diff,item in ((delta,r["main"]),(delta-b[1]+b[0],r["interaction"]["B"]),
                      (linked[4].astype(int)-linked[3],r["primary_location"]),
                      (both[4,:,1].astype(int)-both[3,:,1],r["primary_bound"])):
        same(diff.reshape(13,5).sum(1),item["person"])
        inference(diff.tolist(),item)
    miss = [t for t in range(65) if 0 in z[1,t,:,1]]
    common = [t for t in range(65) if t not in miss and 0 not in z[0,t,:,1]]
    recovered = [t for t in miss if 0 not in z[4,t,:,1]]
    old = r["old_support"]
    same([old["incomplete"],old["common"],old["restored"],old["restored_correct"]],
         [len(miss),len(common),len(recovered),b[4,recovered].sum()])
    for subset,key in ((miss,"missing"),(common,"joint")):
        for k,name in enumerate(ROUTES):
            same(old[key][name]["both"],b[k,subset].sum())
    same(old["common_changed"],[(z[i,common,:,1]!=z[i+3,common,:,1]).any(1).sum() for i in (0,1)])


def audit(run,pin,before,past,out):
    pp = receipt(run/"scored",pin,code())["parent"]
    require(receipt(run/"blind",pp,locked())["parent"]==ACTORS,"lock")
    require(receipt(before/"blind",ACTORS,previous())["parent"]==VISUAL,"candidates")
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"labels")
    a = table(run/"blind/selected.npz")
    e = table(run/"scored/evaluation.npz")
    ev = table(past/"scored/evaluation.npz")
    same(e["y"],ev["y"])
    verify(poses(past),table(before/"blind/pred.npz"),ev,a,e)
    check(a,e,json_at(run/"scored/results.json"))
    result = dict(candidates=int(a["counts"].sum()),choices=int(a["ids"].size),
                  predictions=int(a["pred"].size),paired_comparisons=len(PAIRS)*3,
                  resampled_comparisons=4,discrepancies=0)
    dump(out,result)
    print(result)


if __name__=="__main__":
    run,pin,*args = sys.argv[1:]
    audit(Path(run),pin,*map(Path,args))
