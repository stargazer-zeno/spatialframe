"""Audit MQ202 from native pose channels, explicit substitutions and weighted ranks.

python -B scripts/mq202_audit.py RUN SCORE_PIN MQ201 MQ198 MQ180 MQ197 NEW_JSON
Does not use the grid generator, quadratic shortcut or pair-count bootstrap.
"""
import sys
from pathlib import Path
import numpy as np
from mq180_data import prepare, sign
from mq198_lock import params, cpu
from mq201_capture import read
from mq202_axes import AXES, CAPTURE, METHODS
from mq202_score import (receipt,code,locked,table,require,old_score,EVAL,BLIND,VOTES,J,
                         dump,json_at,same)

close = np.testing.assert_allclose


def sweep(d,a,g,r,p):
    """Reconstruct every modified pose before normalising, including all four peaks."""
    pos,largest = 0,0.
    for v,label in enumerate(r["pred"]):
        best = (np.inf,-1,-1)
        radius = np.inf
        if label==0:
            require(np.isnan(r["scores"][v]).all() and not r["counts"][v].any(),"abstain")
            continue
        original = a["xy"][v]
        for axis in range(4):
            joint = 4+axis//2
            k = axis%2
            values = d[("rx","ry")[k]][v,0,joint-4].astype(float)
            n = len(values)
            mid = float(d["center"][v,0,k])
            span = float(d["scale"][v,0,k])
            locations = mid-span/2+np.arange(n)*span/n
            close(locations[np.argmax(values)],original[joint,k],atol=1e-7,rtol=0)
            b = np.flatnonzero((locations>=0)&(locations<(3840,2160)[k]))
            f = slice(pos,pos+len(b))
            same(g["i"][f],v)
            same(g["j"][f],axis)
            same(g["bin"][f],b)
            same(r["counts"][v,axis],len(b))
            xy = np.broadcast_to(original,(len(b),8,2)).copy()
            xy[:,joint,k] = locations[b]
            x,good,_,_ = prepare(xy,np.ones(xy.shape[:2],bool))
            require(good.all(),"valid coordinates")
            z = cpu(x,np.full(len(b),v//10),p)[:,1]
            largest = max(largest,float(np.max(abs(z-g["z"][f]))))
            same(sign(z),sign(g["z"][f]))
            rev = label*sign(z)==-1
            same(rev,r["reverse"][f])
            same(int(rev.sum()),r["flipped"][v,axis])
            gap = values.max()-values[b]
            same(gap,g["gap"][f])
            if rev.any():
                w = b[rev][np.argmin(gap[rev])]
                best = min(best,(float(values.max()-values[w]),axis,int(w)))
                radius = min(radius,float(abs(x[rev,8+axis]-a["x"][v,8+axis]).min()))
            pos += len(b)
        same(r["selected"][v],best[1:])
        c = d["pts"][v,0,13:15,2].min()
        length = np.linalg.norm(original[0]+original[1]-original[2]-original[3])/2
        shift = np.linalg.norm(a["measured"][v,1:,4:6,:2]-original[4:6],axis=2).mean(1)
        close(r["scores"][v],[best[0],abs(a["values"][v,1]),c,radius,*(-shift/length)],
              rtol=1e-10,atol=1e-10)
    require(pos==len(g["i"]) and largest<1e-6,"complete sweep")
    return largest


def weighted(x,y,h,weights):
    """Accumulate error mass before each tie group, weighted by subject frequency."""
    _,idx = np.unique(x,return_inverse=True)
    bins = int(idx.max())+1
    hist = np.zeros((13,bins,2),dtype=np.int64)
    np.add.at(hist,(h,idx,y.astype(int)),1)
    wrong = weights@hist[:,:,1]
    right = weights@hist[:,:,0]
    denom = 2*right.sum(1)*wrong.sum(1)
    num = ((2*np.cumsum(wrong,axis=1)-wrong)*right).sum(1)
    return np.divide(num,denom,out=np.full(len(num),np.nan),where=denom>0)


def rankings(r,y,e,report,flags):
    ok = r["pred"]!=0
    error = (r["pred"]!=y)&ok
    same(e["error"],error)
    same(e["flags"],flags)
    same(e["y"],y)
    mask = (r["pred"]==y).reshape(-1,2)
    same(report["pairs"]["both"],int(mask.all(1).sum()))
    same(report["pairs"]["incomplete"],int((~ok).reshape(-1,2).any(1).sum()))
    rng = np.random.default_rng(20270102)
    weights = np.ones((10014,13),dtype=int)
    weights[1:14] -= np.eye(13,dtype=int)
    for row in weights[14:]:
        row[:] = np.bincount(rng.integers(0,13,13),minlength=13)
    x = r["scores"][ok]
    rep = np.stack([weighted(col,error[ok],r["h"][ok],weights) for col in x.T],axis=1)
    close(rep,e["replicates"],atol=1e-14,rtol=0,equal_nan=True)
    for j,key in enumerate(METHODS):
        stat = report["inference"]["methods"][key]
        close(rep[0,j],stat["auc"])
        close(np.nanpercentile(rep[14:,j]-rep[14:,1],[2.5,97.5]),stat["delta_ci"])
        for row in report["review"][key]:
            order = np.argsort(x[:,j],kind="stable")
            cutoff = x[order[row["budget"]-1],j]
            a,b = x[:,j]<cutoff,x[:,j]==cutoff
            count = error[ok][a].sum()+error[ok][b].mean()*(row["budget"]-a.sum())
            close(row["errors"],count)
    groups = dict(all=np.ones(len(y),bool),first=np.arange(len(y))%2==0,
                  second=np.arange(len(y))%2==1,aligned=flags==1,conflict=flags==-1,
                  uncertain=flags==0,finite=ok&(r["flipped"].sum(1)>0),
                  no_flip=ok&(r["flipped"].sum(1)==0))
    groups.update({f"person_{i+1:02d}":np.arange(len(y))//10==i for i in range(13)})
    groups.update({k:r["selected"][:,0]==i for i,k in enumerate(AXES)})
    for key,m in groups.items():
        item = report["groups"][key]
        same([item[k] for k in ("n","answered","errors","missing")],
             [m.sum(),(m&ok).sum(),(m&error).sum(),(m&~ok).sum()])
        for j,name in enumerate(METHODS):
            score = r["scores"][:,j]
            bad,good = score[m&error],np.sort(score[m&ok&~error])
            if len(bad)*len(good):
                earlier = np.searchsorted(good,bad,"left")+np.searchsorted(good,bad,"right")
                close(1-earlier.mean()/(2*len(good)),item["auc"][name])
            else:
                require(item["auc"][name] is None,"undefined ranking")
    return len(groups)


def audit(run,pin,latest,past,old,prior,out):
    parent = receipt(run/"scored",pin,code())["parent"]
    require(receipt(run/"blind",parent,locked())["parent"]==VOTES,"lock")
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"targets")
    d = read(latest/"capture",CAPTURE)
    a = table(latest/"blind/pred.npz")
    g,r = (table(run/"blind"/f"{k}.npz") for k in ("grid","risk"))
    same(a["pred"][:130,1],r["pred"])
    gap = sweep(d,a,g,r,params(old,prior))
    ev = table(past/"scored/evaluation.npz")
    e = table(run/"scored/evaluation.npz")
    report = json_at(run/"scored/results.json")
    n = rankings(r,ev["y"][:,:,1].reshape(-1),e,report,ev["flags"][J])
    check = dict(max_gap_mm=gap,candidates=len(g["i"]),groups=n,weighted_auc=int(e["replicates"].size),
                 discrepancies=0)
    dump(out,check)
    print(check)


if __name__=="__main__":
    run,pin,*args = sys.argv[1:]
    audit(Path(run),pin,*map(Path,args))
