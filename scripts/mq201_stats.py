"""Summaries of MQ201 paired predictions and post-lock knee distances for mq201_score."""
import numpy as np
from mq190_stats import groups
from mq200_stats import metrics
from mq201_apply import HEADS, METHODS, J, same


def distance(pts,ref):
    direct = np.linalg.norm(pts-ref,axis=-1).mean(-1)
    swapped = np.linalg.norm(pts[...,::-1,:]-ref,axis=-1).mean(-1)
    return direct,swapped<direct


def precision(err,swap,base,mask):
    x,b = err[mask],base[mask]
    return dict(n=len(x),mean=float(x.mean()) if len(x) else None,
                median=float(np.median(x)) if len(x) else None,
                swap=int(swap[mask].sum()),improved=int((x<b).sum()),
                tied=int((x==b).sum()),worse=int((x>b).sum()))


def transition(baseline,new,truth,delta,mask):
    gain = (baseline!=truth)&(new==truth)
    loss = (baseline==truth)&(new!=truth)
    return {key:dict(n=int(f.sum()),gain=int((gain&f).sum()),loss=int((loss&f).sum()),
                     changed=int(((baseline!=new)&f).sum()))
            for key,f in (("better",mask&(delta<0)),("equal",mask&(delta==0)),
                          ("worse",mask&(delta>0)))}


def summarize(a,d):
    y,h = d["y"],d["ids"]
    same(h,np.repeat(np.arange(13),5))
    same(y[:,:,0],y[:,:,2])
    same(y[:,0,1],y[:,1,1])
    pred = a["pred"].reshape(len(METHODS),65,2,3)
    points = a["xy"].reshape(len(METHODS),130,8,2)[:,:,4:6]
    ref = d["uv"][:,4:6]
    err,swap = distance(points,ref)
    good = a["available"].reshape(len(METHODS),130)
    flags = d["flags"][J]
    masks = dict(all=np.ones(65,bool),**groups(flags),
                 **{k:d[k] for k in ("reverse","same","other")})
    views = dict(all=np.ones(130,bool),aligned=flags==1,conflict=flags==-1,uncertain=flags==0,
                 first=np.arange(130)%2==0,second=np.arange(130)%2==1,
                 available=good[0],eligible=a["gate"][:,1,2],
                 aligned_pairs=masks["aligned"].repeat(2))
    result = dict(summary={},distance={},sensors={},movement={},people={})
    for key,mask in masks.items():
        result["summary"][key] = {
            route:{head:metrics(pred[m,mask,:,j],pred[0,mask,:,j],y[mask,:,j],h[mask],key=="all")
                   for j,head in enumerate(HEADS)} for m,route in enumerate(METHODS)}
    hit = (pred==y).all(2)
    for m,name in enumerate(METHODS):
        result["people"][name] = hit[m].reshape(13,5,3).sum(1).tolist()
        result["distance"][name] = {k:precision(err[m],swap[m],err[0],v) for k,v in views.items()}
        diff = err[m]-err[0]
        b = pred[:,:,:,1].reshape(len(METHODS),130)
        t = y[:,:,1].reshape(130)
        links = {key:transition(b[0],b[m],t,diff,mask) for key,mask in views.items()}
        links["paired"] = transition(hit[0,:,1],hit[m,:,1],np.ones(65,bool),
                                       diff.reshape(65,2).mean(1),masks["all"])
        result["movement"][name] = links
    for m,name in enumerate(("native","flip","tight")):
        q = a["measured"][:,m,4:6]
        e,s = distance(q[:,:,:2],ref)
        ok = ((q[:,:,2]>=.5)&((q[:,:,:2]>=0)&(q[:,:,:2]<(3840,2160))).all(-1)).all(-1)
        result["sensors"][name] = {k:dict(**precision(e,s,err[0],v),valid=int(ok[v].sum()),
           usable=int(a["gate"][v,m,2].sum()),mean_min_score=float(q[v,:,2].min(1).mean()))
           for k,v in views.items() if v.any()}
    return result,dict(error=err,swap=swap,hit=hit,**masks)
