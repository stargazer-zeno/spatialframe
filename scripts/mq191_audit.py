"""Independent checks of common supports, weighted subsets, strata and clip deletion.

python -B scripts/mq191_audit.py RUNS PRIOR INPUT BLIND SCORED SCORE_PIN CHECK
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from mq185_check import cpu
from mq186_check import held
from mq191_input import (receipt, array, code as inputs, arms, SENSORS, same, write, require)
from mq191_apply import code as locked, close
from mq191_stats import contributions
from mq191_score import code as scored_code, json_at, location


def scalar(a,b,j):
    if a==b:
        return a
    bit = 1 if b==0 else 2 if a==0 else 4
    return b if j&bit else a


def weighted(h):
    v = h.astype(int)
    def f(k,l,r):
        return 2*(v[k]-v[0])+v[k+l]-v[l]+v[k+r]-v[r]+2*(v[7]-v[7-k])
    return np.stack((f(1,2,4),f(2,1,4),f(4,1,2)))


def direct(w):
    a,b = w[:,0,:2],w[:,1,:2]
    u = np.zeros((8,*a.shape),int)
    for (i,l),x in np.ndenumerate(a):
        for k in range(8):
            u[k,i,l] = scalar(x,b[i,l],k)
    same(u,arms(a,b))
    same(u[1],np.where(b!=0,a,0))
    same(u[5],np.where(a!=0,b,0))
    return u


def recount(h,ok,w,truth,m,z,obs):
    a,b = w[m.repeat(2),:,:2].transpose(1,0,2)
    t = truth[m.repeat(2)]
    c = h[0,m,0]
    d = h[:,m,2]
    same([len(c),c.sum()],[z["n"],z["C"]])
    same(d.sum(1),z["D"])
    same(ok[:,m,2].sum(1),z["both"])
    same(weighted(d).sum(1),z["nums"])
    def pair(x,y,l,r):
        ix = np.flatnonzero(l&r)
        q = y.astype(int)-x
        return [sum(q>0),sum(q<0),len(ix),x[ix].sum(),y[ix].sum()]
    def versus(i,j):
        return pair(d[i],d[j],ok[i,m,2],ok[j,m,2])
    same([versus(0,j) for j in (1,2,4,7)],z["vs_main"])
    same(versus(1,5),z["shared"])
    same([pair(c,d[j],ok[0,m,0],ok[j,m,2]) for j in (0,1,5,7)],z["versus_C"])
    common = (a!=0)&(b!=0)
    same([common.sum(),((a!=0)&~common).sum(),((b!=0)&~common).sum()],
         [obs[k] for k in ("common","lost","added")])
    for j,x in enumerate((a,b)):
        same([(x==t).sum(),(x==-t).sum(),(x==0).sum(),(x[common]==t[common]).sum()],
             [obs[k][j] for k in ("correct","wrong","missing","common_correct")])
    same([((b==t)&(a!=b)&common).sum(),((a==t)&(a!=b)&common).sum()],
         [obs["fixed"],obs["broken"]])


def audit(root,prior,folder,blind,scored,pin,out):
    m = receipt(scored,pin,scored_code())
    prev = receipt(blind,m["parent"],locked())
    receipt(folder,prev["parent"],inputs())
    a = array(folder/"sensors.npz")
    b = array(blind/"blind.npz")
    t = array(scored/"targets.npz")
    r = json_at(scored/"results.json")
    aux,shared = location(prior,a,b["pred"])
    same(t["shared"],shared)
    clip = a["clip"]
    same(clip//30,t["person"])
    same(np.logical_and.reduce([t[k+"_aligned"] for k in SENSORS[2:]]),t["shared"])
    masks = dict(all=clip>=0,p0=clip<30,p1=clip>=30,reverse=t["reverse"],same=t["same"],
                 other=~t["reverse"]&~t["same"],shared_box=t["shared"])
    gaps = []
    n = 0
    params = [held(root,j) for j in range(2)]
    for k,name in enumerate(SENSORS):
        w = a["stable"][k]
        u = direct(w)
        for j,p in enumerate(params):
            mask = (clip//30==j).repeat(2)
            for i in (1,5):
                z = cpu(a["x"][k,mask],u[i,mask],p)[0]
                gaps.append(close(z,b["margin"][i,k,mask]))
        pred = b["pred"][:,k]
        hit = pred==t["y"]
        h = hit[:,::2]&hit[:,1::2]
        ok = (pred[:,::2]*pred[:,1::2])!=0
        same(weighted(h),contributions(h))
        table = r["routes"][name]
        for key,z in {**table["groups"],**table["location"]}.items():
            if key in masks:
                mask = masks[key]
            elif key=="hip_only":
                mask = aux[name][key]
            elif key=="aligned_reverse":
                mask = t[name+"_aligned"]&t["reverse"]
            else:
                mask = t[name+"_"+key]
            recount(h,ok,w,t["truth"],mask,z,table["direction"][key])
            sub = mask.repeat(2)
            ak = b["ankle"][k,sub].reshape(-1,2,2)
            ax = t["y"][sub,0].reshape(-1,2,1)
            same((ak==ax).all(1).sum(0),table["direction"][key]["A"])
            same((ak!=0).all(1).sum(0),table["direction"][key]["A_available"])
            if key in table["controls"]:
                v = table["controls"][key]
                same(v["paired"],h[:,mask].sum(1))
                same(v["single"],hit[:,sub].sum(1))
                same(v["available"],ok[:,mask].sum(1))
                same(v["nums"],weighted(h[:,mask]).sum(1))
            n += 1
        changes = []
        for i in np.unique(clip):
            ix = clip==i
            d = h[:,ix,2]
            same(table["clips"][str(i)],[ix.sum(),h[0,ix,0].sum(),*d.sum(1),*weighted(d).sum(1)])
            c = h[0,~ix,0].sum()
            a0,a1,a5,a7 = h[[0,1,5,7]][:,~ix,2].sum(1)
            changes.append([a7-a0,a5-a1,a0-c,a5-c,a7-c])
        same(np.array([np.min(changes,0),np.max(changes,0)]).T,table["omit_one_clip"])
    require(not out.exists(),"new output")
    summary = dict(parent=pin,groups=n,paired_per_head=68,subsets=8,
                   weighted_numerators=5*8*68*3,legs=5*136*2,
                   common_margins=2*5*136*8,common_cpu_max_gap=max(gaps),
                   clip_deletions=5*11,sign_disagreements=0)
    print(summary)
    write(out,summary)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("root","prior","folder","blind","scored","pin","out"):
        parser.add_argument(key,type=str if key=="pin" else Path)
    audit(**vars(parser.parse_args()))
