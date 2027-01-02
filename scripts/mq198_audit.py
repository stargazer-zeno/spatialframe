"""Independent recount for MQ198 sealed routes.

python -B scripts/mq198_audit.py RUN SCORED_PIN NEW_JSON
Check locations, votes, uncertainty and strata from raw locked choices.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from math import dist
import numpy as np
from mq188_media import json_at
from mq189_measure import JOINTS
from mq190_audit import locate, label
from mq198_score import (receipt, code, locked, recover, ROUTES, table, same, require, dump)


def tally(indices,z,base,y):
    n = len(indices)
    hits = [[int(z[t,j])==int(y[t,j]) for j in range(2)] for t in indices]
    misses = [[int(z[t,j])==0 for j in range(2)] for t in indices]
    previous = [all(base[t]==y[t]) for t in indices]
    common = [0 not in z[t] and 0 not in base[t] for t in indices]
    hit = list(map(all,hits))
    change = [int(h)-int(p) for h,p in zip(hit,previous,strict=True)]
    totals = dict(both=sum(hit),one=sum(sum(r)==1 for r in hits),zero=sum(not any(r) for r in hits),
                  missing=sum(map(sum,misses)),incomplete=sum(map(any,misses)),views=sum(map(sum,hits)),
                  ends=[sum(r[j] for r in hits) for j in range(2)],
                  double_wrong=sum(all(z[t]==-y[t]) for t in indices))
    def within(flags):
        return sum(ok and bool(v) for ok,v in zip(common,flags,strict=True))
    d = dict(n=n,gain=change.count(1),loss=change.count(-1),common=sum(common),
             gain_common=within([x>0 for x in change]),loss_common=within([x<0 for x in change]),
             old_common=within(previous),new_common=within(hit))
    return totals,d


def check(indices,z,ref,y,stats):
    same(stats["n"],len(indices))
    for j,k in enumerate(("C","B","L")):
        a,b = tally(indices,z[:,:,j],ref[:,:,j],y[:,:,j])
        require(a==stats["heads"][k],"totals")
        require(all(v==stats["vs_reference"][k][key] for key,v in b.items()),"paired")
    _,b = tally(indices,z[:,:,2],z[:,:,0],y[:,:,0])
    require(all(v==stats["L_C"][key] for key,v in b.items()),"regularization")


def identify(rows,uv,a,flags):
    status = [locate(r,pt) for r,pt in zip(rows,uv,strict=True)]
    for k,route in enumerate(ROUTES):
        counts = [0]*4
        for i,(row,value) in enumerate(zip(rows,status,strict=True)):
            f = value[k]
            same(0 if f is None else 1 if f else -1,flags[k,i])
            person = row["choices"][route][0]
            if person is None:
                require(not a["good"][k,i],"no selection")
                continue
            p = [row["joints"][person][j] for j in JOINTS]
            ok = [score>=.5 and 0<=x<3840 and 0<=y<2160 for x,y,score in p]
            same(ok,a["joint_ok"][k,i])
            same([v[:2] for v in p],a["uv"][k,i])
            for j in range(4):
                lo,hi = 2*j,2*j+1
                if ok[lo] and ok[hi]:
                    def gap(flip):
                        return sum(dist(p[q][:2],uv[i,q^flip]) for q in (lo,hi))
                    counts[j] += int(gap(1)<gap(0))
        yield route,counts,[label([status[i][k],status[i+1][k]]) for i in range(0,130,2)]


def inference(changes,data):
    d = [sum(changes[i:i+5]) for i in range(0,65,5)]
    patterns = list(product((1,-1),repeat=13))
    exceed = sum(abs(sum(x*s for x,s in zip(d,signs,strict=True)))>=abs(sum(d)) for signs in patterns)
    loo = [(sum(d)-j)*20/12 for j in d]
    rng = np.random.default_rng(20270102)
    boot = [sum(d[j] for j in rng.integers(13,size=13))*20/13 for _ in range(10000)]
    limits = np.quantile(boot,[.025,.975])
    s = data["uncertainty"]
    np.testing.assert_allclose([min(loo),max(loo),*limits,exceed/8192,sum(d)*20/13],
          [*s["leave_pp"],*s["interval_pp"],s["p"],data["macro_pp"]],atol=1e-10)


def audit(run,pin,path):
    out = run/"scored"
    parent = receipt(out,pin,code())["parent"]
    cap = receipt(run/"blind",parent,locked())["parent"]
    rows = recover(run/"panel",run/"capture",cap)
    a = table(run/"blind/votes.npz")
    r = json_at(out/"results.json")
    s = table(out/"evaluation.npz")
    y,ref = s["y"],s["ref"]
    same(y,np.sign(s["target"][:,:,[0,1,0]]))
    same(y[:,:,1],np.repeat(y[:,0:1,1],2,axis=1))
    masks = dict(all=list(range(65)),reverse=[],same=[],other=[])
    for t,target in enumerate(s["target"]):
        strong = min(abs(x) for x in target.flat)>=100
        key = "same" if y[t,0,0]==y[t,1,0] else "reverse"
        masks[key if strong else "other"].append(t)
    z = a["pred"].reshape(4,65,2,3)
    cells = 0
    for route,counts,tags in identify(rows,s["uv"],a,s["flags"]):
        same(counts,r["geometry"][route]["swaps"]["swap_closer"])
        if route=="frame":
            continue
        for tag in ("aligned","conflict","uncertain"):
            group = [i for i,v in enumerate(tags) if v==tag]
            check(group,z[ROUTES.index(route)],ref,y,r["location"][route][tag]["performance"])
            cells += 1
    for name,p in zip(("reference",)+ROUTES,[ref,*z],strict=True):
        for key,indices in masks.items():
            check(indices,p,ref,y,r["counts"][key][name])
            cells += 1
        for h,row in enumerate(r["per_person"]):
            ids = range(5*h,5*h+5)
            same(row["held"],h)
            same(row["methods"][name]["both"],[sum(all(p[i,:,j]==y[i,:,j]) for i in ids)
                                               for j in range(3)])
    u = z[ROUTES.index("largest")]
    wins = [all(u[i,:,0]==y[i,:,0]) for i in range(65)]
    prev = [all(ref[i,:,0]==y[i,:,0]) for i in range(65)]
    losses = json_at(out/"failures.json")
    same([v["clip"] for v in losses],[30*(i//5)+9+5*(i%5) for i,v in enumerate(wins) if not v])
    inference([int(a)-int(b) for a,b in zip(wins,prev,strict=True)],r["primary"])
    info = dict(views=len(rows),choices=len(rows)*4,groups=cells,paired_comparisons=4*cells,
                person_counts=13*5*3,failures=len(losses),resamples=10000,patterns=8192,
                disagreements=0,reassigned=False)
    dump(path,info)
    print(info)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("pin")
    cli.add_argument("path",type=Path)
    audit(**vars(cli.parse_args()))
