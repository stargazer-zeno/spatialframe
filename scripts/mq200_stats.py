"""Aggregate MQ200 single-image choices and paired hits for mq200_score."""
from collections import Counter
from itertools import combinations
import numpy as np
from mq180_stats import uncertainty
from mq190_stats import groups
from mq198_stats import totals, compared
from mq200_lock import HEADS, ROUTES, same, require

PRIMARY = ROUTES.index("contrast")


def metrics(p,base,y,h,ci=False):
    c = compared(p,base,y,h)
    if ci:
        e = (p==y).all(1).astype(int)-(base==y).all(1)
        pp = np.array([100*e[h==j].mean() for j in np.unique(h)])
        same(c["macro_pp"],pp.mean())
        c["uncertainty"] = uncertainty(pp)
    return dict(**totals(p,y),**c,changed_views=int((p!=base).sum()),
                changed_pairs=int((p!=base).any(1).sum()))


def uniform(n,p,y):
    """One independent draw per camera. Rejects are included in the denominator."""
    require(n.sum()==len(p) and len(n)==2*len(y) and n.min()>=1,"uniform coverage")
    truth = np.repeat(y.reshape(-1,3),n,axis=0)
    starts = n.cumsum()-n
    q = np.add.reduceat((p==truth).astype(float),starts,axis=0)/n[:,None]
    available = np.add.reduceat((p!=0).astype(float),starts,axis=0)/n[:,None]
    return q.reshape(-1,2,3),available.reshape(-1,2,3)


def count_pairs(ids,p,mask):
    x = ids[mask]
    z = p[mask]
    tab = Counter()
    for row,values in zip(x,z,strict=True):
        for i,j in combinations(range(len(row)),2):
            delta = (row[i]-row[j])*(values[i]-values[j])
            tab["concordant" if delta>0 else "discordant" if delta<0 else "ties"] += 1
    return dict(tab)


def location(f,base,ids,mask):
    return dict(views=int(mask.sum()),changed=int(((ids[:,0]!=ids[:,1])&mask).sum()),
        agree=int(((f==1)&mask).sum()),conflict=int(((f==-1)&mask).sum()),
        uncertain=int(((f==0)&mask).sum()),fixed=int(((f==1)&(base==-1)&mask).sum()),
        lost=int(((f==-1)&(base==1)&mask).sum()))


def selection(rows,a,trace,flags):
    sizes = a["counts"]
    multi = sizes>1
    ids = a["ids"]
    area = np.empty(len(a["pred"]))
    z = 0
    for r in rows:
        for x,y,u,v in r["boxes"][1:]:
            area[z] = (u-x)*(v-y)
            z += 1
    same(z,len(area))
    same(area[a["index"][0]],np.maximum.reduceat(area,sizes.cumsum()-sizes))
    mean = np.add.reduceat(area,sizes.cumsum()-sizes)/sizes
    details = {}
    for k,key in enumerate(ROUTES):
        active = area[a["index"][k]]
        f = flags[k]
        reasons = Counter(q[key][1] for q in trace)
        details[key] = dict(reasons=dict(reasons),aligned_pairs=int(groups(f)["aligned"].sum()),
            disagreements={name:int((ids[:,k]!=ids[:,s]).sum()) for s,name in enumerate(ROUTES)},
            area_ratio_mean_vs_max=float(np.mean(active[multi]/area[a["index"][0,multi]])),
            larger_than_mean=int(((active>mean)&multi).sum()),
            **{label:location(f,flags[0],ids[:,[0,k]],mask) for label,mask in
               (("all",np.ones(len(f),bool)),("multi",multi),("one",~multi))})
    # Compare the ranking within each image only.
    starts = (sizes.cumsum()-sizes)[1:]
    scores = a["logits"]
    diff = scores[:,0]-scores[:,1]
    rank = count_pairs(np.array(np.split(area,starts),dtype=object),
                       np.array(np.split(diff,starts),dtype=object),multi)
    return dict(single=int((~multi).sum()),multi=int(multi.sum()),area_vs_contrast=rank,policy=details)


def summarize(rows,a,trace,flags,y,h,masks):
    z = a["chosen"].reshape(len(ROUTES),65,2,3)
    q,ok = uniform(a["counts"],a["pred"],y)
    table,baseline = {},z[0]
    for tag,mask in masks.items():
        per = {}
        for k,name in enumerate(ROUTES):
            per[name] = {key:metrics(z[k,mask,:,j],baseline[mask,:,j],y[mask,:,j],h[mask],tag=="all")
                         for j,key in enumerate(HEADS)}
        per["uniform"] = {key:dict(views=float(q[mask,:,j].sum()),
                both=float(q[mask,:,j].prod(1).sum()),paired=float(ok[mask,:,j].prod(1).sum()))
                for j,key in enumerate(HEADS)}
        table[tag] = per
    by = []
    for i in range(13):
        m = h==i
        s = {}
        for k,name in enumerate(ROUTES):
            t = metrics(z[k,m,:,1],baseline[m,:,1],y[m,:,1],h[m])
            s[name] = dict(both=(z[k,m]==y[m]).all(1).sum(0).tolist(),
                           gain=t["gain"],loss=t["loss"],incomplete=t["incomplete"])
        by.append(dict(held=i,methods=s))
    comparisons = {name:metrics(z[PRIMARY,:,:,1],z[k,:,:,1],y[:,:,1],h) for k,name in enumerate(ROUTES)}
    return dict(times=65,views=130,people=13,heads=HEADS,policies=ROUTES,summary=table,
             contrast_B_vs=comparisons,per_person=by,selection=selection(rows,a,trace,flags))
