"""MQ179 named-minus-generic effect of an occluded candidate relative to a control.

Input axes are images, models, cells (QO GO QC QT GC GT), then methods.
The counts are retention of the original training proxy even for altered inputs.
"""
import numpy as np
from mq77_policy import require, sign
from mq138_score import holm
from mq177_stats import interaction, grouped, SEED, REPS
from mq179_readout import MODELS, METHODS, CELLS


def matches(v,base,correct):
    """Score against a binary anchor without treating a tie as an opposite vote."""
    require(base.shape==correct.shape==(len(v),) and correct.dtype==bool
            and np.isin(base,[-1,1]).all() and np.isin(v,[-1,0,1]).all(),"anchor")
    shape = (len(v),)+(1,)*(v.ndim-1)
    return (v!=0) & ((v==base.reshape(shape))==correct.reshape(shape))


def triple(d):
    return [int((d>0).sum()),int((d==0).sum()),int((d<0).sum())]


def paired(h,v,aligned,c,t):
    """C minus T. A positive delta means that hiding T lost a proxy hit."""
    d = h[:,c]-h[:,t]
    return dict(net=int(d.sum()),loss_if_T=int(sum(d>0)),gain_if_T=int(sum(d<0)),
                changed=int(sum(v[:,c]!=v[:,t])),margin_C_vs_T=triple(sign(aligned[:,c]-aligned[:,t])))


def summarize(hits,votes,margins,groups,main):
    require(hits.shape==votes.shape==margins.shape==(len(groups),6,4)
            and hits.dtype==bool and np.isfinite(margins).all(),"matched axes")
    h = hits.astype(int)
    out = {}
    for i,name in enumerate(METHODS):
        a = h[:,:,i]
        v = votes[:,:,i]
        x = margins[:,:,i]
        named = paired(a,v,x,2,3)
        generic = paired(a,v,x,4,5)
        row = dict(counts=a.sum(0).tolist(),empty=(v==0).sum(0).tolist(),Q=named,G=generic,
                   interaction=named["net"]-generic["net"],
                   noun_changed=[int(sum(v[:,c]!=v[:,t])) for c,t in ((0,1),(2,4),(3,5))],
                   vs_O=[int(sum(v[:,c]!=v[:,o])) for c,o in ((2,0),(3,0),(4,1),(5,1))])
        if i:
            diff = a-h[:,:,0]
            effect = interaction(diff[:,2:])
            row.update(net=diff.sum(0).tolist(),fixed=(diff>0).sum(0).tolist(),
                       harmed=(diff<0).sum(0).tolist(),vs_L=int(effect.sum()),
                       images=triple(effect))
            if main:
                _,ix,n = np.unique(groups,return_inverse=True,return_counts=True)
                w = np.bincount(ix,weights=effect)
                row.update(groups=triple(w),macro_pp=float(100*np.mean(w/n)),
                           contrast=grouped(effect,groups))
                if name=="R":
                    row["per_group"] = [dict(n=int(s),delta=int(z)) for s,z in zip(n,w,strict=True)]
        out[name] = row
    return out


def evaluate(x,z,ok,box):
    v,m,g,ix = x["answer"],x["margins"],x["group"],x["ix"]
    require(v.shape==m.shape==(76,2,6,4) and len(set(ix))==76 and
            np.array_equal(sign(m),v) and np.array_equal(z["group"][ix],g) and
            np.array_equal(z["sha"][ix],x["sha"]) and np.array_equal(z["clean"][ix],x["clean"])
            and np.array_equal(z["votes"][ix,:,5:9],v[:,:,0]) and
            np.array_equal(z["ix"][x["pos"]],ix) and np.all(z["active"][ix]),"panel identity")
    require(box.dtype==bool and box.shape==(242,) and sum(box)==184 and sum(box[ix])==56 and
            len(set(g))==20 and sum(x["clean"])==59 and len(set(g[x["clean"]]))==18,"support")
    base = z["votes"][:,:,0]
    require(ok.shape==base.shape==(242,2) and np.array_equal(ok.sum(0),[195,178]),"receipts")
    anchors = z["votes"][:,:,5:9]
    a = matches(anchors,base[:,0],ok[:,0])
    require(np.array_equal(a,matches(anchors,base[:,1],ok[:,1])),"historical agreement")
    keep = matches(v,base[ix,0],ok[ix,0])
    require(np.array_equal(keep,matches(v,base[ix,1],ok[ix,1])),"cross-check")
    # Orient changes within each readout. Only direction counts cross interfaces.
    aligned = m*(base[ix,0]*np.where(ok[ix,0],1,-1))[:,None,None,None]
    masks = dict(primary=np.ones(len(ix),bool),clean=x["clean"],box=box[ix],miss=~box[ix])
    models = {}
    for j,key in enumerate(MODELS):
        scopes = {k:dict(n=int(sum(sel)),groups=len(set(g[sel])),
                     methods=summarize(keep[sel,j],v[sel,j],aligned[sel,j],g[sel],k=="primary"))
                  for k,sel in masks.items()}
        old = {str(len(idx)):a[idx,j].sum(0).tolist() for idx in
               (np.arange(242),z["ix"],np.flatnonzero(z["active"]),ix)}
        models[key] = dict(anchors=old,scopes=scopes)
    tests = [r["scopes"]["primary"]["methods"]["R"]["contrast"] for r in models.values()]
    for t,p in zip(tests,holm([t["p"] for t in tests]),strict=True):
        t["holm"] = float(p)
    return dict(models=models,cells=CELLS,methods=METHODS,seed=SEED,resamples=REPS,
                primary="R vs L, QC - QT - GC + GT",triples="positive, zero, negative",
                noun_changed_order="O C T",vs_O_order="QC QT GC GT")
