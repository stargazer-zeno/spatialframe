"""Independently verify MQ205 from raw detector records, margins and training targets.

python -B scripts/mq205_audit.py RUN SCORED_PIN MQ180 NEW_JSON
Recount selections and paired successes without calling the experiment statistics.
"""
from itertools import product
from math import dist
from pathlib import Path
import sys
import numpy as np
from mq189_measure import JOINTS
from mq190_audit import extremum
from mq205_score import table,dump,receipt,locked,code,same,require,json_at,recover,records

POLICIES = ("center","largest")
ORDER = dict(matched=(1,0),swapped=(0,1),body_only=(1,1),camera_only=(0,0))


def recount(row,ref):
    x,y = (ref[2]+ref[3])/2
    cover,errors,eligible = [],{},[]
    areas,central = {},{}
    for k,(a,b,c,d) in enumerate(row["boxes"][1:],1):
        if a<=x<c and b<=y<d:
            cover.append(k)
        areas[k] = -(c-a)*(d-b)
        central[k] = dist(((a+c)/2,(b+d)/2),(1920,1080))
        pts = [row["joints"][k][j] for j in JOINTS]
        if all(0<=u<3840 and 0<=v<2160 and f>=.5 for u,v,f in pts):
            errors[k] = sum(dist(pt[:2],g) for pt,g in zip(pts,ref,strict=True))/8
            s = [(pts[0][j]+pts[1][j])/2 for j in (0,1)]
            h = [(pts[2][j]+pts[3][j])/2 for j in (0,1)]
            if dist(s,h)>=1:
                eligible.append(k)
    nearest = extremum(errors)
    match = nearest if cover==[nearest] and row["info"]["people"]<=8 else None
    ids = [extremum({j:q[j] for j in eligible}) or 0 for q in (central,areas)]
    if row["info"]["people"]>8:
        ids = [0,0]
    flags = [0 if not k or match is None else 1 if k==match else -1 for k in ids]
    return ids,flags,len(eligible)


def check_samples(roster,old,e):
    with np.load(old/"panel/aux.npz",allow_pickle=False) as z:
        clips,frames = z["clip"],z["frame"]
    with np.load(old/"panel/fit.npz",allow_pickle=False) as z:
        truth = z["targets"]
    for i,r in enumerate(roster):
        expected = 30*(i//10)+(10,11,12,13,15,16,17,18,20,21)[i%10]
        same(r["clip"],expected)
        uses = np.flatnonzero((clips==expected)&(frames%50==0))
        idx = uses[len(uses)//2]
        same([e["rid"][i],r["frame"]],[idx,frames[idx]])
        same(e["target"][i],truth[idx,[0,2]])
        for view,cam in enumerate((0,2)):
            values = truth[idx,cam]
            same(e["y"][i,view],[vote(values[1]),vote(values[0])])


def vote(x):
    return int(x>1e-7)-int(x< -1e-7)


def verify(rows,a,e):
    for v,(row,ref) in enumerate(zip(rows,e["uv"],strict=True)):
        ids,flags,valid = recount(row,ref)
        same(a["eligible"][v],valid)
        same(a["ids"][:,v],ids)
        same(e["flags"][:,v],flags)
        for j,k in enumerate(ids):
            if k:
                same(a["uv"][j,v],[row["joints"][k][u][:2] for u in JOINTS])
            else:
                require(not a["good"][j,v],"abstained")
            p = [vote(x) if k else 0 for x in a["raw"][j,v]]
            same(a["pred"][j,v],p)
            same(a["crossed"][j,:,v//2,v%2],[[p[x],p[y]] for x,y in ORDER.values()])


def buckets(t,e,k):
    y = e["y"][t]
    flags = list(e["flags"][k,2*t:2*t+2])
    result = ["all"]
    c = sum(u!=v for u,v in y)
    if 0 in y:
        result.append("boundary")
    else:
        result.append(("zero","one","two")[c])
        if c:
            result.append("conflict_axes")
    if abs(e["target"][t]).min()<100:
        result.append("other")
    else:
        result.append("reverse" if y[0,1]!=y[1,1] else "same")
    if flags==[1,1]:
        result.append("aligned")
        if "conflict_axes" in result:
            result.append("aligned_conflict_axes")
    else:
        result.append("conflict" if -1 in flags else "uncertain")
    return result


def check_set(indices,z,y,s):
    same(s["n"],len(indices))
    wins = {}
    for key,(b,c) in ORDER.items():
        stats = s["methods"][key]
        rates = []
        for q,(j,axis) in enumerate(((b,"body"),(c,"camera"))):
            per_view = [[z[t,v,j]!=0 and z[t,v,j]==y[t,v,q] for v in range(2)] for t in indices]
            got = [all(r) for r in per_view]
            miss = [[z[t,v,j]==0 for v in range(2)] for t in indices]
            item = stats[axis]
            same([item["views"],item["correct"],item["incomplete"],item["missing"]],
                 [sum(map(sum,per_view)),sum(got),sum(map(any,miss)),sum(map(sum,miss))])
            rates.append(got)
        pairs = list(zip(*rates,strict=True))
        same([stats[q] for q in ("all_four","body_failed","camera_failed","both_failed")],
             [pairs.count(p) for p in ((True,True),(False,True),(True,False),(False,False))])
        wins[key] = [all(row) for row in pairs]
    for key in ("swapped","body_only","camera_only"):
        d = list(zip(wins["matched"],wins[key],strict=True))
        r = s["matched_minus"][key]
        same([r["gain"],r["loss"],r["both"],r["neither"]],
             [d.count(p) for p in ((True,False),(False,True),(True,True),(False,False))])
    return wins


def inference(x,r):
    changes = [sum(x[t:t+10]) for t in range(0,130,10)]
    same(changes,r["per_subject"])
    same(sum(changes),r["total"])
    values = [10*sum(a*b for a,b in zip(changes,h,strict=True))/13
              for h in product((-1,1),repeat=13)]
    probs = sum(abs(v)>=abs(values[-1]) for v in values)/8192
    rng = np.random.default_rng(20270102)
    boot = [10*sum(changes[i] for i in rng.integers(13,size=13))/13 for _ in range(10000)]
    loo = [10*(sum(changes)-d)/12 for d in changes]
    u = r["uncertainty"]
    np.testing.assert_allclose([probs,min(loo),max(loo),*np.quantile(boot,[.025,.975]),values[-1]],
             [u["p"],*u["leave_pp"],*u["interval_pp"],r["macro_pp"]],atol=1e-10)


def audit(run,pin,old,path):
    score = run/"scored"
    bp = receipt(score,pin,code())["parent"]
    cp = receipt(run/"blind",bp,locked())["parent"]
    rows = recover(run/"panel",run/"capture",cp)
    roster = records(run/"panel")
    a = table(run/"blind/votes.npz")
    e = table(score/"evaluation.npz")
    r = json_at(score/"results.json")
    check_samples(roster,old,e)
    verify(rows,a,e)
    y = e["y"]
    count = 0
    for k,policy in enumerate(POLICIES):
        z = a["pred"][k].reshape(130,2,3)
        p = r[policy]
        for group,summary in p["sets"].items():
            indices = [t for t in range(130) if group in buckets(t,e,k)]
            wins = check_set(indices,z,y,summary)
            count += 1
            if group=="all":
                for j in range(13):
                    same([sum(hit[10*j:10*j+10]) for hit in wins.values()],p["by_person"][j])
                if k==0:
                    missed = [t for t,v in enumerate(wins["matched"]) if not v]
                    same([q["clip"] for q in json_at(score/"failures.json")],[roster[t]["clip"] for t in missed])
        for key,axes in (("joint",(0,1)),("body",(0,)),("camera",(1,))):
            def pass_both(t,pair):
                return all(z[t,v,pair[j]]!=0 and z[t,v,pair[j]]==y[t,v,j] for v in (0,1) for j in axes)
            delta = [int(pass_both(t,(1,0)))-int(pass_both(t,(0,1))) for t in range(130)]
            inference(delta,p["tests"][key])
    require(r["primary"]==r["center"]["tests"]["joint"] and count==26,"primary")
    out = dict(views=len(rows),choices=int(a["ids"].size),truth_values=int(y.size),
               assigned_votes=int(a["crossed"].size),sets=count,comparisons=count*3,
               paired_tests=6,verified_failures=len(missed),discrepancies=0)
    dump(path,out)
    print(out)


if __name__=="__main__":
    run,pin,old,out = sys.argv[1:]
    audit(Path(run),pin,Path(old),Path(out))
