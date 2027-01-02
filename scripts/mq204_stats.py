"""Measurement and paired tests for MQ204. Used only after the selection lock."""
from collections import Counter
import numpy as np
from mq180_stats import uncertainty
from mq198_stats import totals
from mq200_stats import metrics
from mq203_stats import contrast,transition,switch,locations
from mq204_lock import require,same,HEADS,ROUTES

PAIRS = {name:(i,0) for i,name in enumerate(ROUTES) if i}
PAIRS.update(skeleton_random=(3,4),skeleton_motion=(3,2))
MEASURES = ("native","near","far","drop_near","drop_far","skeleton","random")


def panel(native,z):
    require(z.shape==(len(native),4,3) and native.shape==(len(native),3),"measures")
    orig = native[:,0]-native[:,1]
    near,far,first,last = (z[:,:,0]-z[:,:,1]).T
    return np.stack((orig,near,far,orig-near,orig-far,far-near,last-first),axis=1)


def paired(values,valid,ref):
    """Compare within a view. The consensus may refer to an ineligible detection."""
    ids = np.flatnonzero(valid)+1
    require(len(values)==len(ids) and np.isfinite(values).all(),"values")
    if not ref:
        return "unresolved",None
    if ref not in ids:
        return "ineligible",None
    if len(ids)==1:
        return "no_rival",None
    return "included",np.stack((values[ids==ref][0],values[ids!=ref].mean(0)))


def marginal(q,h):
    d = q[:,0]-q[:,1]
    p = np.array([d[h==i].mean() for i in np.unique(h)])
    r = dict(target=float(q[:,0].mean()),others=float(q[:,1].mean()),delta=float(d.mean()),
             win=int((d>0).sum()),tie=int((d==0).sum()),lose=int((d<0).sum()),
             people=len(p),macro=float(p.mean()))
    if len(p)>1:
        u = uncertainty(p)
        r.update(interval=u["interval_pp"],leave=u["leave_pp"],p=u["p"],patterns=u["patterns"])
    return r


def evidence(a,refs):
    values = panel(a["native"],a["masked"])
    included,people,reasons = [],[],Counter()
    start = row = 0
    for i,(n,m,ref) in enumerate(zip(a["counts"],a["eligible"],refs,strict=True)):
        reason,q = paired(values[row:row+m],a["valid"][start:start+n],ref)
        reasons[reason] += 1
        if q is not None:
            people.append(i//10)
            included.append(q)
        row += m
        start += n
    same([row,start],[330,381])
    group = np.stack(included)
    stats = {k:marginal(group[:,:,j],np.array(people)) for j,k in enumerate(MEASURES)}
    return dict(coverage=dict(reasons),measures=stats)


def summarize(a,flags,y,h):
    same(h,np.repeat(np.arange(13),5))
    require(flags.shape==(7,130) and np.isin(flags,[-1,0,1]).all(),"location flags")
    z = a["pred"].reshape(7,65,2,3)
    hit = (z==y).all(2)
    good = (flags==1).reshape(7,65,2).all(2)
    bound = hit&good[:,:,None]
    table,comp = {},{}
    for i,name in enumerate(ROUTES):
        heads = {}
        for j,head in enumerate(HEADS):
            heads[head] = dict(**totals(z[i,:,:,j],y[:,:,j]),bound=int(bound[i,:,j].sum()),
                               person=hit[i,:,j].reshape(13,5).sum(1).tolist())
        table[name] = dict(location=locations(flags[i]),heads=heads)
    for name,(i,b) in PAIRS.items():
        heads = {}
        for j,head in enumerate(HEADS):
            c = metrics(z[i,:,:,j],z[b,:,:,j],y[:,:,j],h,name=="skeleton" and head=="B")
            c["bound_change"] = transition(bound[b,:,j],bound[i,:,j])
            heads[head] = c
        comp[name] = dict(heads=heads,selection=switch(a["ids"][i],a["ids"][b],flags[i],flags[b]),
                          alignment=transition(good[b],good[i]))
    main = contrast(bound[3,:,1],bound[0,:,1])
    check = comp["skeleton"]["heads"]["B"]["bound_change"]
    same(main["total"],check["gain"]-check["loss"])
    result = dict(table=table,comparisons=comp,main=main,direction=contrast(hit[3,:,1],hit[0,:,1]),
                  location=contrast(good[3],good[0]),control=contrast(bound[3,:,1],bound[4,:,1]))
    return result,dict(hit=hit,bound=bound,flags=flags,y=y)
