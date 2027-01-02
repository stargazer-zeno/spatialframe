"""Check MQ182 using sign sets, independent per-axis masks and bit flips.

python -B scripts/mq182_audit.py PANEL PIN WORLDS GPU SCORED SCORE NEW_JSON
Uses CPU root-product geometry and a separate complete enumeration of noise.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from mq182_data import versions, receipt, read, dump, require, same, sign, SIZES
from mq182_worlds import code
from mq182_check import reference
from mq182_stats import sources, KEYS, STATES


def unique(vote,local,valid,observed):
    """Compute intervals over feasible values. Empty and all-tied sets are distinct."""
    ok = valid.copy()
    for j in (0,1):
        ok &= (local[...,j]==observed[:,:,None,j])|(observed[:,:,None,j]==0)
    lo = np.where(ok[...,None],vote,2).min(2)
    hi = np.where(ok[...,None],vote,-2).max(2)
    axes = (hi==lo)&(hi!=0)
    agree = (hi==vote[:,:,0]).all(-1)
    nonempty = ok.any(2)
    return nonempty,ok[:,:,0],axes,agree,ok


def states(have,original,fixed,agree):
    s = np.full(have.shape,3,dtype=int)
    s[original] = 4
    s[fixed&agree] = 2
    s[fixed&~agree] = 1
    s[fixed&original] = 5
    s[~have] = 0
    return s


def compare(tally,out):
    same([tally[k] for k in STATES],[np.count_nonzero(out==j) for j in range(6)])


def inspect(stat,d,w,private):
    m,l = w["margins"],w["local"]
    vote,side = sign(m),sign(l)
    truth = side[:,:,0]
    donor = np.empty(len(m),int)
    _,first,sizes = np.unique(d["clip"],return_index=True,return_counts=True)
    for i,n in zip(first,sizes,strict=True):
        donor[i:i+n] = np.roll(np.arange(i,i+n),-(n//3))
    same(donor,d["donor"])
    alt = (vote!=vote[:,:,:1])&w["valid"][...,None]
    possible = alt.any(2)
    same(possible,private["uncertain"])
    correct = d["pred"]==vote[:,:,0]
    for key,n in SIZES.items():
        take = d[key]
        summary = stat["groups"][key]
        same(summary["n"],n)
        g = summary["geometry"]
        same(g["ambiguous"],possible[take].sum(0))
        changed = ((m[take]*vote[take,:,:1])<=-100)&w["valid"][take,...,None]
        same(changed.any(2).sum(0),g["far"])
        same(changed.all(-1).any(2).sum(0),g["shared_far"])
        same(changed.any(2).all(-1).sum(0),g["both_far"])
        for j,name in enumerate(("C","B")):
            section = summary["errors"][name]
            u = possible[take,:,j]
            wrong = ~correct[take,:,j]
            gap = abs(d["target"][take,:,j])
            for label,mask in (("all",gap>=0),("under200",gap<200),("over_or_equal200",gap>=200)):
                for k,eligible in (("fixed",~u),("ambiguous",u)):
                    c = section["rates"][label][k]
                    same([c["n"],c["errors"]],[(mask&eligible).sum(),(mask&eligible&wrong).sum()])
            ix = d["subject"][take]
            values = []
            for who in set(ix):
                a,b = (~u[ix==who],u[ix==who])
                if a.any() and b.any():
                    err = wrong[ix==who]
                    values.append(100*(err[b].mean()-err[a].mean()))
            same(len(values),section["comparable"])
            if values:
                np.testing.assert_allclose(np.mean(values),section["mean_within_pp"])
    all_cues = (truth*0,truth*[1,0],truth*[0,1],truth,truth[:,:,[1,0]],truth[donor])
    for i,(name,obs) in enumerate(zip(KEYS,all_cues,strict=True)):
        have,orig,axes,agree,ok = unique(vote,side,w["valid"],obs)
        view = states(have,orig,axes.all(2),agree)
        pair = states(have.all(1),orig.all(1),axes.all((1,2)),agree.all(1))
        same(view,private["view"][:,:,i])
        same(pair,private["pair"][:,i])
        distinct = np.zeros_like(have,dtype=int)
        for p in itertools.product((-1,0,1),repeat=2):
            distinct += (((vote==p).all(-1))&ok).any(2)
        for key in SIZES:
            take = d[key]
            r = stat["groups"][key]["conditions"][name]
            for j in (0,1):
                compare(r["view"][j],view[take,j])
            compare(r["pair"],pair[take])
            same(r["unique_axes"],axes[take].sum(0))
            same(r["patterns"],np.bincount(distinct[take].ravel(),minlength=5))
            same(r["worlds"],np.bincount(ok[take].sum(2).ravel(),minlength=5))
            same(r["changed_pairs"],(truth[take]!=obs[take]).any((1,2)).sum())
    for key in SIZES:
        take = d[key]
        ix = d["subject"][take]
        s = private["pair"][take]
        delta = (s[:,3]==5).astype(int)-(s[:,0]==5)
        r = stat["groups"][key]["effect"]
        same(delta.sum(),r["extra"])
        diff = [100*delta[ix==who].mean() for who in sorted(set(ix))]
        np.testing.assert_allclose([x["pp"] for x in r["people"]],diff)
        np.testing.assert_allclose(np.mean(diff),r["macro_pp"])
    take = d["LR_reverse"]&(truth!=0).all((1,2))
    counts = np.zeros((5,6),int)
    for bits in itertools.product((-1,1),repeat=4):
        obs = truth[take]*np.reshape(bits,(2,2))
        h,r,a,b,_ = unique(vote[take],side[take],w["valid"][take],obs)
        bins = states(h.all(1),r.all(1),a.all((1,2)),b.all(1))
        counts[bits.count(-1)] += np.bincount(bins,minlength=6)
    same(stat["noise"]["hamming_by_status"],counts)
    same(int(take.sum()),stat["noise"]["n"])
    for r in stat["noise"]["expected"]:
        p = r["bit_flip"]
        rate = sum(row*p**i*(1-p)**(4-i) for i,row in enumerate(counts))/take.sum()
        np.testing.assert_allclose([r[k] for k in ("empty","definite_wrong","definite_right","open","retained_resolved")],
                                   [rate[0],rate[1],rate[2]+rate[5],rate[3]+rate[4],rate[5]])
    return dict(views=int(private["view"].size),pairs=int(private["pair"].size),
                noise_cases=int(counts.sum()),groups=len(SIZES),disagreements=0)


def audit(panel,pin,worlds,gpu,scored,score,out):
    receipt(panel,pin,versions())
    require(receipt(worlds,gpu,code())["parent"]==pin,"parent")
    check = receipt(scored,score,sources())
    require(check["gpu"]==gpu and check["panel"]==pin,"score")
    geom = read(panel/"geometry.npz")
    worlds,_ = reference(geom["xyz"],geom["K"])
    stats = json.loads((scored/"results.json").read_bytes())
    result = inspect(stats,read(panel/"context.npz"),worlds,read(scored/"status.npz"))
    dump(out,result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k,t in (("panel",Path),("pin",str),("worlds",Path),("gpu",str),
                ("scored",Path),("score",str),("out",Path)):
        p.add_argument(k,type=t)
    audit(**vars(p.parse_args()))
