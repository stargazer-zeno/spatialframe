"""Verify MQ184 reference predictions, direct 81-state pairs and group inference.

python -B scripts/mq184_audit.py PANEL PIN RUN FIT SCORED SCORE NEW_JSON
Derive the observation law independently and gate only after a paired outcome.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from mq184_data import receipt, read, versions, sign, dump, require, same
from mq184_fit import code
from mq184_stats import sources

STATES = list(itertools.product((1,-1,0),repeat=2))


def independent_votes(x,e,b,idx):
    s = x["s"][idx]
    a = b["amplitude"][idx]
    base = e["held"][idx,:,0]
    truth = sign(e["target"][idx,:,0])
    choice = []
    for mask in STATES:
        def effect(k,sensor):
            return np.sum(a[:,:,k]*sensor*mask,axis=2)
        d = effect(0,s)
        values = (0,d,effect(1,s),d*.6,effect(2,x["y"][idx]),effect(3,x["delayed"][idx]),
                  effect(4,s),effect(1,s[:,:,[1,0]]),effect(1,x["delayed"][idx]))
        choice.append(np.stack([sign(base+delta)==truth for delta in values],axis=2))
    return np.stack(choice)


def probability(name):
    t = {"perfect":(1,1),"none":(0,0),"onlyL":(1,0),"onlyR":(0,1)}
    if name in t:
        return np.array([float(pair==t[name]) for pair in STATES])
    p = {"stress":.2,"jointFlip":.2,"p0":0.,"p10":.1,"p30":.3,"p50":.5}[name]
    out = {state:0. for state in STATES}
    for l,r in itertools.product((0,1),repeat=2):
        keep = (.75 if l else .25)*(.75 if r else .25)
        if name=="jointFlip":
            out[(l,r)] += keep*(1-p)
            out[(-l,-r)] += keep*p
        else:
            for a,b in itertools.product((-1,1),repeat=2):
                out[(l*a,r*b)] += keep*(p if a<0 else 1-p)*(p if b<0 else 1-p)
    return np.array(list(out.values()))


def recount(x,e,b,stats,t):
    same(stats["methods"],["B","D","R","S","Y","T","F","Swap","Late"])
    idx = np.flatnonzero(e["LR_reverse"])
    votes = independent_votes(x,e,b,idx)
    bodies = sign(e["held"][idx,:,1])==sign(e["target"][idx,:,1])
    gate = bodies[:,[0,2]].all(1)
    n = len(idx)
    ids = x["subject"][idx]
    close = lambda a,b:np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-10)
    # Accumulate per-state indicators independently of the factored implementation.
    grid = np.zeros((9,9,5,9))
    people = np.zeros((9,9,13,9))
    prob = probability("stress")
    primary = np.zeros((n,9))
    overlap = np.zeros_like(primary)
    for i,j in itertools.product(range(9),repeat=2):
        left,right = votes[i,:,0],votes[j,:,2]
        cam = left&right
        win = cam&gate[:,None]
        common = win&win[:,2:3]
        grid[i,j] = np.stack([v.sum(0) for v in (win,cam,left.astype(int)+right,
                                win[:,2:3]&~win,win&~win[:,2:3])])
        for h in range(13):
            people[i,j,h] = win[ids==h].mean(0)*100
        primary += prob[i]*prob[j]*win
        overlap += prob[i]*prob[j]*common
    close(primary,t["joint"][idx])
    close(overlap,t["overlap"][idx])
    for name,group in stats["scenarios"].items():
        p = probability(name)
        close(p.sum(),1.)
        r = group["LR_reverse"]
        expected = np.einsum("i,j,ijcd->cd",p,p,grid)
        actual = np.asarray([r[k] for k in ("expected","camera_both","camera_single","gain_R","loss_R")])
        close(expected,actual)
        by_id = np.einsum("i,j,ijhd->hd",p,p,people)
        close(by_id.mean(0),r["macro_pct"])
        if name=="stress":
            close(by_id,r["subjects"])
            rng = np.random.default_rng(20270102)
            counts = np.array([np.bincount(rng.integers(0,13,size=13),minlength=13) for _ in range(10000)])
            flips = 1-2*((np.arange(8192)[:,None]>>np.arange(13))&1)
            for m,record in r["comparisons"].items():
                delta = by_id[:,2]-by_id[:,stats["methods"].index(m)]
                close(delta,record["delta_pp"])
                close(np.percentile(counts@delta/13,[2.5,97.5]),record["interval_pp"])
                # Re-evaluate signs from reported unrounded per-person changes.
                u = np.asarray(record["delta_pp"])
                close((abs(flips@u)>=abs(u.sum())-1e-10).mean(),record["flip_p"])
    for key,m in stats["scenarios"]["stress"].items():
        if key.startswith(("MR","LM")):
            continue
        take = e[key]
        close(t["joint"][take].sum(0),m["expected"])
        close((t["joint"][take,2,None]-t["overlap"][take]).sum(0),m["gain_R"])
        close((t["joint"][take]-t["overlap"][take]).sum(0),m["loss_R"])
    return dict(primary=n,methods=9,paired_patterns=n*81,settings=len(stats["scenarios"]),
                people=13,flips=8192,bootstrap=10000,disagreements=0)


def audit(panel,pin,run,fit,scored,score,out):
    receipt(panel,pin,versions())
    require(receipt(run,fit,code())["parent"]==pin,"input")
    m = receipt(scored,score,sources())
    require(m["panel"]==pin and m["fit"]==fit,"score")
    stat = json.loads((scored/"results.json").read_bytes())
    result = recount(read(panel/"train.npz"),read(panel/"eval.npz"),read(run/"learned.npz"),
                     stat,read(scored/"expected.npz"))
    dump(out,result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,t in (("panel",Path),("pin",str),("run",Path),("fit",str),
                ("scored",Path),("score",str),("out",Path)):
        p.add_argument(k,type=t)
    audit(**vars(p.parse_args()))
