"""Independent MQ183 sign-pattern and grouped uncertainty recount.

python -B scripts/mq183_audit.py PANEL PIN RUN GPU SCORED SCORE NEW_JSON
Uses per-row integer patterns and resamples via group multiplicities.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq183_data import require, read, receipt, versions, dump, same
from mq183_measure import code
from mq183_stats import sources


def encode(t):
    """Code 0 means incomplete. The four complete patterns run from -- to ++."""
    return np.where((t[...,:2]==0).any(-1),0,1+2*(t[...,0]>0)+(t[...,1]>0))


def check_order(v,summary):
    same(np.bincount(v,minlength=5)[1:],[summary[k] for k in ("--","-+","+-","++")])


def compare(a,b,expected,ix):
    same([ix.sum(),a[ix].sum(),b[ix].sum(),(a&~b&ix).sum(),(~a&b&ix).sum()],
         [expected[k] for k in ("n","paired","control","paired_only","control_only")])


def block(g,cat,z,stats,primary):
    a,b = encode(z).T
    y = (a==b)&(a>0)
    opposite = np.isin(a,[2,3])&(b>0)
    reverse = (a==encode(z[:,1,1::-1]))&(a>0)
    ctr = stats["controls"]
    compare(y,reverse,ctr["swap"],np.ones(len(g),bool))
    compare(y,reverse,ctr["swap_opposite"],opposite)
    _,u = np.unique(g,return_inverse=True)
    k = len(set(g))
    rng = np.random.default_rng(20270102)
    w = np.array([np.bincount(rng.integers(k,size=k),minlength=k)
                  for _ in range(10000)],dtype=float)
    size = np.bincount(u)
    yes = np.bincount(u,weights=y,minlength=k)
    np.testing.assert_allclose(np.percentile((w@yes)*100/(w@size),[2.5,97.5]),stats["interval"])
    allowed = []
    for i,s in enumerate(cat):
        order = np.flatnonzero(cat==s).tolist()
        allowed.append(order[(order.index(i)+len(order)//2)%len(order)])
    ctrl = (a==b[allowed])&(a>0)
    compare(y,ctrl,ctr["cyclic"],g!=g[allowed])
    compare(y,ctrl,ctr["cyclic_complete"],(g!=g[allowed])&(a>0)&(b>0)&(b[allowed]>0))
    for section in ("all","complete"):
        sparse = section=="complete"
        numerator = np.zeros(len(w))
        den = np.zeros(len(w))
        probs,hits,edges = [],[],0
        for i in range(len(a)):
            eligible = (cat==cat[i])&(g!=g[i])
            if sparse:
                eligible &= (a[i]>0)&(b[i]>0)&(b>0)
            count = int(eligible.sum())
            if not count:
                continue
            matches = eligible&(b==a[i])&(a[i]>0)
            edges += count
            probs.append(matches.sum()/count)
            hits.append(y[i])
            if primary:
                n = w[:,u[eligible]].sum(1)
                same_count = w[:,u[matches]].sum(1)
                mass = w[:,u[i]]*(n>0)
                den += mass
                numerator += mass*(int(y[i])-same_count/np.maximum(n,1))
        r = ctr[section]
        same([len(probs),sum(hits),edges],[r["receivers"],r["paired"],r["edges"]])
        if probs:
            np.testing.assert_allclose([sum(probs),100*(np.mean(hits)-np.mean(probs))],
                                       [r["expected_count"],r["difference_pp"]],atol=1e-11)
        if primary:
            good = den>0
            same(good.sum(),r["supported_draws"])
            np.testing.assert_allclose(np.percentile(100*numerator[good]/den[good],[2.5,97.5]),
                                       r["interval_pp"],atol=1e-10)


def audit(panel,pin,run,gpu,scored,score,out):
    receipt(panel,pin,versions())
    require(receipt(run,gpu,code())["parent"]==pin,"source")
    m = receipt(scored,score,sources())
    require(m["panel"]==pin and m["gpu"]==gpu,"comparison")
    d,z = read(panel/"ledger.npz"),read(run/"trace.npz")
    s = read(scored/"signs.npz")
    for k in ("q","order"):
        same(d[k],s[k])
    stat = json.loads((scored/"results.json").read_bytes())
    t = np.where(z["valid"]&(abs(z["gap"])>1e-12),np.sign(z["gap"]),0).astype(int)
    same(t,z["signs"])
    known = (t[:,:,0]*t[:,:,1]>0)
    same(np.where(known,t[:,:,0],0),z["stable"])
    same(s["stable"],z["stable"][...,:2])
    for key,take in (("full",d["q"]==0),("box",d["q"]==1),("unlinked",d["unlinked"]&(d["q"]==1))):
        g,c = d["group"][take],d["category"][take]
        block(g,c,t[take,0],stat[key],key=="full")
        base = encode(s["stable"][take,0])
        for j,name in enumerate(("main","half","double","inset")):
            r = stat[key]["measurements"][name]
            v = encode(s["stable"][take,j])
            same([(v>0).sum(),((base==v)&(v>0)).sum(),((v>0)&(base==0)).sum(),
                  ((v==0)&(base>0)).sum(),((base!=v)&(v>0)&(base>0)).sum()],
                 [r[k] for k in ("both","retained","added","lost","changed_while_both")])
            check_order(v,r["ordered"])
            for a,view in enumerate(("original","reflected")):
                check_order(encode(t[take,j,a]),r["ordered_views"][view])
            for col,field in enumerate(("left","right","ankles","knees")):
                h = r["channels"][field]
                product = t[take,j,0,col]*t[take,j,1,col]
                same([(product==1).sum(),(product==-1).sum()],[h["agree"],h["opposed"]])
            same(known[take,j,2:].all(1).sum(),r["cross_both"])
    result = dict(panels=len(stat),configurations=len(stat)*4,bootstrap_draws=10000,
                  paired_signs=int(s["stable"].size),control_intervals=2,disagreements=0)
    dump(out,result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,t in (("panel",Path),("pin",str),("run",Path),("gpu",str),
                ("scored",Path),("score",str),("out",Path)):
        p.add_argument(k,type=t)
    audit(**vars(p.parse_args()))
