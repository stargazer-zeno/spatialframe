"""Paired transfers and three-group Shapley attribution for mq199_score."""
from itertools import permutations
import numpy as np
from mq180_stats import uncertainty
from mq198_stats import totals, compared
from mq198_lock import HEADS, same, require

NAMES = ("none","T","K","TK","A","TA","KA","TKA")
BITS = (1,2,4)
ENDS = ("both","left","right")


def hit(z,y):
    return (z==y).all(-1)


def transfers(z,old,ref,y,h,interval=False):
    new,base,prev = (hit(v,y) for v in (z,old,ref))
    up = new & ~base
    down = base & ~new
    d = compared(z,old,y,h)
    d.update(prior_lost=int((prev&~base).sum()),recovered=int((prev&up).sum()),
             other_gains=int((~prev&up).sum()),prior_kept_now_lost=int((prev&down).sum()),
             prior_wrong_now_lost=int((~prev&down).sum()),
             original=totals(old,y),replaced=totals(z,y),projection=totals(ref,y),
             changed_views=int((z!=old).sum()),changed_pairs=int((z!=old).any(1).sum()))
    if interval:
        net = up.astype(int)-down
        by = np.asarray([100*net[h==i].mean() for i in np.unique(h)])
        same(by.mean(),d["macro_pp"])
        d["uncertainty"] = uncertainty(by)
    return d


def selection(z,old,ref,y,h,index):
    def table(mask,ci=False):
        p,b,r,g = (v[mask] for v in (z,old,ref,y))
        return {k:transfers(p[:,:,j],b[:,:,j],r[:,:,j],g[:,:,j],h[mask],ci)
                for j,k in enumerate(HEADS)}
    metrics = {k:table(mask,k=="all") for k,mask in index.items()}
    by = []
    for i in range(13):
        mask = h==i
        res = table(mask)
        by.append(dict(held=i,conflict=int(index["conflict"][mask].sum()),
                       counts={k:[v["original"]["both"],v["replaced"]["both"],v["gain"],
                                  v["loss"],v["recovered"]] for k,v in res.items()}))
    return dict(summary=metrics,people=by)


def paired_grid(idx,end):
    require(idx.ndim==2 and idx.shape[0]==8 and idx.shape[1]%2==0 and end in ENDS,"grid")
    p = idx.reshape(8,-1,2).copy()
    if end!="both":
        hold = 1 if end=="left" else 0
        p[:,:,hold] = p[0,:,hold]
    return p


def marginal(v):
    """Count signed single-step effects per pair, summed over all six permutations."""
    require(v.ndim==2 and v.shape[0]==8 and v.dtype==bool,"subset scores")
    plus = np.zeros((3,v.shape[1]),int)
    minus = np.zeros_like(plus)
    for order in permutations(range(3)):
        old = 0
        for k in order:
            new = old|BITS[k]
            plus[k] += v[new]&~v[old]
            minus[k] += v[old]&~v[new]
            old = new
    net = plus-minus
    same(net.sum(0),6*(v[7].astype(int)-v[0]))
    return plus,minus,net


def differences(v):
    f = v.astype(int).copy()
    for j in BITS:
        for i in range(8):
            if i&j:
                f[i] -= f[i^j]
    same(f[0],v[0])
    same(f.sum(0),v[7])
    return f


def attribute(v,h):
    plus,minus,net = marginal(v)
    f = differences(v)
    value = {}
    per = np.unique(h)
    people = []
    for i in per:
        m = h==i
        counts = v[:,m].sum(1)
        people.append(dict(held=int(i),n=int(m.sum()),both=counts.tolist(),
                           sixths=net[:,m].sum(1).tolist()))
    for j,b in enumerate(BITS):
        same(sum(f[i]*(6//i.bit_count()) for i in range(1,8) if i&b),net[j])
        freq = np.asarray([net[j,h==i].sum() for i in per])
        pp = [100*net[j,h==i].mean()/6 for i in per]
        value[NAMES[b]] = dict(gained=float(plus[j].sum()/6),lost=float(minus[j].sum()/6),
                net=float(net[j].sum()/6),macro_pp=float(np.mean(pp)),
                win_tie_loss=[int((freq>0).sum()),int((freq==0).sum()),int((freq<0).sum())],
                min_pp=float(min(pp)),max_pp=float(max(pp)))
    div = {NAMES[k]:dict(positive=int(f[k].clip(min=0).sum()),
             negative=int(-f[k].clip(max=0).sum()),net=int(f[k].sum())) for k in range(1,8)}
    return dict(shapley=value,dividends=div,people=people),net


def joints(idx,pred,y,h):
    aligned = idx[0].reshape(-1,2)[:,0]//2
    g = y[aligned]
    subjects = h[aligned]
    out,credit = {},[]
    for end in ENDS:
        z = pred[paired_grid(idx,end)]
        out[end] = {}
        by = []
        for j,k in enumerate(HEADS):
            ref = g[:,:,j]
            votes = z[:,:,:,j]
            v = hit(votes,ref)
            attr,net = attribute(v,subjects)
            by.append(net)
            attr["sets"] = {key:dict(**totals(votes[i],ref),
                **compared(votes[i],votes[0],ref,subjects)) for i,key in enumerate(NAMES)}
            out[end][k] = attr
        credit.append(by)
    return out,np.asarray(credit)
