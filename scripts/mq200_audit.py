"""Check MQ200 from scalar distances, stored vectors and enumerated candidate pairs.

python -B scripts/mq200_audit.py RUN PIN MQ198 OUTPUT
Rebuild choices without the ranking code and verify primary inference independently.
"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import product
from math import dist,floor,ceil
import numpy as np
from mq189_measure import JOINTS
from mq190_audit import locate
from mq198_audit import inference
from mq200_capture import code as captured,POSE
from mq200_score import (code,receipt,locked,table,poses,dump,json_at,EVAL,old_score,
                         same,require,HEADS,ROUTES)


def upper(p):
    if not all(0<=x<3840 and 0<=y<2160 and z>=.5 for x,y,z in p[5:13]):
        return None
    dx,dy = [(p[11][j]+p[12][j]-p[5][j]-p[6][j])/2 for j in (0,1)]
    scale = dist((dx,dy),(0,0))
    values = []
    for j in range(5,7):
        s,e,w = (p[v][:2] for v in (j,j+2,j+4))
        a,b = dist(s,e),dist(e,w)
        if min(a,b,scale)<=0:
            return None
        values.append(1-((w[0]-s[0])*dx+(w[1]-s[1])*dy)/(scale*(a+b)))
    return sum(values)/2


def winner(scores,fallback):
    if None in scores:
        return fallback
    best = max(scores)
    return scores.index(best)+1 if scores.count(best)==1 else fallback


def candidates(run,i,r,uv):
    record = json_at(run/"capture"/f"{i:03d}.json")
    c = table(run/"capture"/f"{i:03d}.npz")
    gap = abs((c["image"].astype(float)@c["text"].astype(float).T)*record["scale"]-c["logits"])
    require(gap.max()<1e-4 and record["sha"]==r["sha"],"scores")
    boxes = [[floor(x),floor(y),ceil(u),ceil(v)] for x,y,u,v in r["boxes"][1:]]
    same(boxes,record["bounds"])
    logits = c["logits"]
    x = [s-t for s,t,_ in logits]
    arms = [upper(p) for p in r["joints"][1:]]
    ids = [r["choices"][k][0] for k in ("largest","central","first")]
    ids.extend([winner(scores,ids[0]) for scores in (list(logits[:,0]),list(logits[:,2]),arms,x)])
    status = locate(r,uv)
    center = (uv[2]+uv[3])/2
    covers = [j for j,(a,b,u,v) in enumerate(r["boxes"]) if j and a<=center[0]<u and b<=center[1]<v]
    tags = [0 if status[1] is None else 1 if covers==[j] else -1 for j in ids]
    same(tags[:3],[0 if status[j] is None else 1 if status[j] else -1 for j in (1,3,2)])
    pts = [[p[j][:2] for j in JOINTS] for p in r["joints"][1:]]
    return ids,tags,pts,float(gap.max())


def pairs(a,joint,truth,indices):
    q = 0
    for t in indices:
        j = 2*t
        n,m = a["counts"][j:j+2]
        first = sum(a["counts"][:j])
        people = list(product(range(first,first+n),range(first+n,first+n+m)))
        for l,r in people:
            q += int(a["pred"][l,joint]==truth[t,0] and a["pred"][r,joint]==truth[t,1])/len(people)
    return q


def audit(run,pin,past,out):
    bp = receipt(run/"scored",pin,code())["parent"]
    cp = receipt(run/"blind",bp,locked())["parent"]
    require(receipt(run/"capture",cp,captured())["parent"]==POSE,"pose")
    receipt(past/"scored",EVAL,old_score())
    d = table(past/"scored/evaluation.npz")
    s = table(run/"scored/evaluation.npz")
    a = table(run/"blind/pred.npz")
    r = json_at(run/"scored/results.json")
    rows = poses(past)
    y = np.sign(d["target"][:,:,[0,1,0]])
    same(y,d["y"])
    offset = 0
    gap = 0.
    for i,row in enumerate(rows):
        ids,tags,pts,error = candidates(run,i,row,d["uv"][i])
        gap = max(error,gap)
        same(len(pts),a["counts"][i])
        same(pts,a["points"][offset:offset+len(pts)])
        same(ids,a["ids"][i])
        same(tags,s["flags"][:,i])
        same(a["chosen"][:,i],a["pred"][offset+np.array(ids)-1])
        offset += len(pts)
    same(offset,381)
    views = a["chosen"].reshape(len(ROUTES),65,2,3)
    flags = s["flags"]
    for i,k in enumerate(ROUTES):
        p = r["selection"]["policy"][k]["all"]
        same([int(sum((flags[i]==1)&(flags[0]==-1))),int(sum((flags[i]==-1)&(flags[0]==1)))],
             [p["fixed"],p["lost"]])
    n = 0
    for group,metrics in r["summary"].items():
        idx = list(np.flatnonzero(s[group]))
        for j,key in enumerate(HEADS):
            truth = y[:,:,j]
            expectation = pairs(a,j,truth,idx)
            np.testing.assert_allclose(expectation,metrics["uniform"][key]["both"],atol=1e-10)
            for i,k in enumerate(ROUTES):
                stats = metrics[k][key]
                hits,available,delta = [],[],[]
                for t in idx:
                    matches = [int(views[i,t,v,j]==truth[t,v]) for v in range(2)]
                    hits.append(sum(matches))
                    available.append(0 not in views[i,t,:,j])
                    delta.append(int(all(matches))-int(all(views[0,t,:,j]==truth[t])))
                same([sum(hits),hits.count(2),delta.count(1),delta.count(-1),available.count(False)],
                     [stats[f] for f in ("views","both","gain","loss","incomplete")])
                if (group,k,key)==("all","contrast","B"):
                    inference(delta,stats)
                n += 1
    report = dict(boxes=offset,views=len(rows),choices=len(rows)*len(ROUTES),
                  scores=3*offset,max_logit_gap=gap,paired_tables=n,expectations=3*len(r["summary"]),
                  discrepancies=0)
    dump(out,report)
    print(report)


if __name__=="__main__":
    a = ArgumentParser(description=__doc__)
    for k in ("run","pin","past","out"):
        a.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(a.parse_args()))
