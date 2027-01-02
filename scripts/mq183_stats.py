"""Summarize locked MQ183 signs. No labels or correctness masks are read.

python -B scripts/mq183_stats.py PANEL PANEL_PIN RUN GPU_PIN NEW_DIR
Report coverage, marginal bias, cross-group controls and sampling sensitivity.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq183_data import CONFIGS, read, receipt, versions, require, dump, digest, same
from mq183_measure import code

ORDER = ("left","right","ankles","knees")
PAIRS = [(2,0),(3,1),(2,3),(0,1)]
SEED,REPS = 20270102,10000


def sources():
    return code()+[digest(Path(__file__))]


def panels(d):
    for name,m in (("full",d["q"]==0),("box",d["q"]==1),
                   ("unlinked",(d["q"]==1)&d["unlinked"])):
        yield name,np.flatnonzero(m)


def draws(g):
    labels,ix = np.unique(g,return_inverse=True)
    k = len(labels)
    idx = np.random.default_rng(SEED).integers(k,size=(REPS,k))
    mat = np.zeros((REPS,k),np.int16)
    np.add.at(mat,(np.arange(REPS)[:,None],idx),1)
    return mat[:,ix].astype(float)


def interval(w,z):
    """Resample intact historical groups and count requests within each draw."""
    v = 100*(w@z.astype(float))/w.sum(1)
    return np.percentile(v,[2.5,97.5]).tolist()


def masks(g,cat):
    n = len(g)
    donor = np.arange(n)
    for label in np.unique(cat):
        ix = np.flatnonzero(cat==label)
        donor[ix] = np.roll(ix,-(len(ix)//2))
    eligible = (cat[:,None]==cat[None,:])&(g[:,None]!=g[None,:])
    same(cat[donor],cat)
    return donor,eligible


def match(x,y):
    return ((x==y)&(x!=0)).all(-1)


def adjusted(exact,hits,possible,w=None):
    """Average over eligible donors per receiver, then average over receivers."""
    possible = possible.astype(float)
    hits = hits*possible
    den = possible.sum(1)
    ok = den>0
    out = dict(receivers=int(ok.sum()),edges=int(den.sum()),paired=int(exact[ok].sum()))
    if ok.any():
        prob = hits[ok].sum(1)/den[ok]
        out.update(expected_count=float(prob.sum()),difference_pp=float(100*(exact[ok]-prob).mean()))
    if w is not None:
        total = w@possible.T
        active = w*(total>0)
        rows = active.sum(1)>0
        null = (w@hits.T)/np.maximum(1,total)
        effect = (active*(exact-null)).sum(1)
        out["supported_draws"] = int(rows.sum())
        if rows.any():
            out["interval_pp"] = np.percentile(100*effect[rows]/active[rows].sum(1),[2.5,97.5]).tolist()
    return out


def controls(g,cat,t,w=None):
    x,y = t[:,0,:2],t[:,1,:2]
    ok = (x!=0).all(1)&(y!=0).all(1)
    exact = match(x,y)
    swap = match(x,y[:,::-1])
    donor,allowed = masks(g,cat)
    take = allowed[np.arange(len(g)),donor]
    cross = match(x,y[donor])
    comparisons = match(x[:,None],y[None,:])
    supported = allowed&ok[:,None]&(y!=0).all(1)[None,:]
    diff = ok&(x[:,0]!=x[:,1])
    def row(ix,b):
        return dict(n=int(ix.sum()),paired=int(exact[ix].sum()),control=int(b[ix].sum()),
                    paired_only=int((ix&exact&~b).sum()),control_only=int((ix&b&~exact).sum()))
    return dict(swap=row(np.ones(len(g),bool),swap),swap_opposite=row(diff,swap),
                cyclic=row(take,cross),cyclic_complete=row(take&supported[np.arange(len(g)),donor],cross),
                all=adjusted(exact,comparisons,allowed,w),
                complete=adjusted(exact,comparisons,supported,w))


def countpair(x):
    """Ordered left/right, plus means ankle farther from camera than its knee."""
    return {key:int(((x[:,0]==a)&(x[:,1]==b)).sum())
            for key,a,b in (("--",-1,-1),("-+",-1,1),("+-",1,-1),("++",1,1))}


def coverage(stable):
    seen = stable!=0
    both = seen[:,:2].all(1)
    return dict(n=len(stable),both=int(both.sum()),left_only=int((seen[:,0]&~seen[:,1]).sum()),
                right_only=int((seen[:,1]&~seen[:,0]).sum()),neither=int((~seen[:,:2].any(1)).sum()),
                cross_both=int(seen[:,2:].all(1).sum()),ordered=countpair(stable),
                opposite=int((both&(stable[:,0]!=stable[:,1])).sum()))


def overlap(bounds,i,j):
    a,b = bounds[:,i],bounds[:,j]
    return ((np.minimum(a[:,1::2],b[:,1::2])-np.maximum(a[:,::2],b[:,::2]))>0).all(1)


def channel(v,t,magnitude,intersect):
    missing = ~v.all(1)
    ties = ~missing&(t==0).any(1)
    agree = t[:,0]*t[:,1]>0
    conflict = t[:,0]*t[:,1]<0
    require((missing.astype(int)+ties+agree+conflict==1).all(),"outcome partition")
    def marginal(a):
        return dict(near_or_negative=int((a<0).sum()),far_or_positive=int((a>0).sum()),unknown=int((a==0).sum()))
    return dict(agree=int(agree.sum()),opposed=int(conflict.sum()),missing=int(missing.sum()),ties=int(ties.sum()),
                overlap=int(intersect.sum()),stable_overlap=int((intersect&agree).sum()),
                original=marginal(t[:,0]),reflected=marginal(t[:,1]),
                relative_quartiles=np.percentile(magnitude[v],[25,50,75]).tolist() if v.any() else [])


def summary(d,p):
    table = {}
    for name,ix in panels(d):
        g,cat = d["group"][ix],d["category"][ix]
        base = p["stable"][ix,0]
        primary = (base[:,:2]!=0).all(1)
        w = draws(g)
        rs = dict(n=len(ix),groups=len(set(g)),interval=interval(w,primary),
                  controls=controls(g,cat,p["signs"][ix,0],w if name=="full" else None),
                  categories={str(k):coverage(base[cat==k]) for k in np.unique(cat)},measurements={})
        for q,method in enumerate(CONFIGS):
            t,y = p["signs"][ix,q],p["stable"][ix,q]
            valid = p["valid"][ix,q]
            mag = p["relative"][ix,q]
            for_view = {k:countpair(t[:,j]) for j,k in enumerate(("original","reflected"))}
            info = {key:channel(valid[:,:,j],t[:,:,j],mag[:,:,j],overlap(d["bounds"][ix,q],*PAIRS[j]))
                    for j,key in enumerate(ORDER)}
            available = (y[:,:2]!=0).all(1)
            retain = match(base[:,:2],y[:,:2])
            results = coverage(y)
            results.update(ordered_views=for_view,channels=info,retained=int(retain.sum()),
                           changed_while_both=int((primary&available&~retain).sum()),
                           lost=int((primary&~available).sum()),added=int((~primary&available).sum()))
            rs["measurements"][method] = results
        table[name] = rs
    return table


def main(panel,pin,run,gpu,out):
    receipt(panel,pin,versions())
    require(receipt(run,gpu,code())["parent"]==pin,"input")
    trace = read(run/"trace.npz")
    d = read(panel/"ledger.npz")
    stats = summary(d,trace)
    for name,x in stats.items():
        print(name,x["n"],[x["measurements"][m]["both"] for m in CONFIGS],x["interval"])
        print(x["controls"]["all"])
    out.mkdir()
    np.savez(out/"signs.npz",q=d["q"],order=d["order"],stable=trace["stable"][:,:,:2])
    with (out/"results.json").open("x") as stream:
        print(json.dumps(stats,sort_keys=True,separators=(",",":"),allow_nan=False),file=stream)
    dump(out/"seal.json",dict(panel=pin,gpu=gpu,code=sources(),
             files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("score",digest(out/"seal.json"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("pin")
    p.add_argument("run",type=Path)
    p.add_argument("gpu")
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
