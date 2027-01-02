"""MQ202 single-axis risk primitives for mq202_lock and offline verification.

Inputs are MQ201 native knee responses and held-out single-view predictions.
No other camera, evaluation mask or reference joint enters this module.
"""
from pathlib import Path
import numpy as np
from mq180_data import require, same, receipt, sign, digest, prepare
from mq193_fit import sources, table
from mq198_lock import cpu
from mq201_capture import read
from mq201_apply import code as previous

PLAN = Path(__file__).resolve().parents[1]/"reports/mq202_axes/protocol.md"
PIN = "a9423416c400268d8202a233580b40b98ea4bb6aa51d4dbea5eaabaf112c8db8"
CAPTURE = "880308624573ddeaa405a15ae9f89f5f45ee21f68f25ac7e7f0e252622fa950a"
VOTES = "2664b576bd99c4ba19737609c7b387b9274d4007c39a003d6827e77be1054bf3"
AXES = ("left_x","left_y","right_x","right_y")
LENGTHS = np.array([384,512,384,512])
LIMITS = np.array([3840,2160,3840,2160])
METHODS = ("loss","margin","confidence","radius","mirror","tight")


def code():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN,CAPTURE,VOTES]+sources("202_axes")


def native(latest):
    require(receipt(latest/"blind",VOTES,previous())["parent"]==CAPTURE,"MQ201 votes")
    d = read(latest/"capture",CAPTURE)
    a = table(latest/"blind/pred.npz")
    xy = a["xy"][:130]
    x,ok,_,_ = prepare(xy,a["valid"][:130])
    same(x,a["x"][:130])
    same(ok,a["available"][:130])
    raw = a["values"][:130,1]
    pred = a["pred"][:130,1]
    same(pred,np.where(ok,sign(raw),0))
    h = a["h"][:130]
    same(h,np.repeat(np.arange(13),10))
    p = xy[:,4:6]
    same(p,d["pts"][:,0,13:15,:2])
    hip = xy[:,2:4].mean(1)
    torso = np.linalg.norm(xy[:,:2].mean(1)-hip,axis=-1)
    rx,ry = d["rx"][:,0],d["ry"][:,0]
    conf = (rx.max(2)+ry.max(2))/2
    same(conf,d["pts"][:,0,13:15,2])
    c,s = d["center"][:,0],d["scale"][:,0]
    loc = np.stack((rx.argmax(-1)/384,ry.argmax(-1)/512),axis=-1)
    require((conf>0).all(),"valid knee peaks")
    np.testing.assert_allclose(c[:,None]+(loc-.5)*s[:,None],p,rtol=0,atol=1e-6)
    return dict(raw=raw,pred=pred,h=h,x=x,rx=rx,ry=ry,c=c,s=s,hip=hip,
                torso=torso,confidence=conf.min(1),knees=p)


def grid(d):
    """Return one row per admissible coordinate in view, axis, bin order."""
    arrays = []
    for j,width in enumerate(LENGTHS):
        k = j%2
        r = d["rx" if k==0 else "ry"][:,j//2].astype(np.float64)
        require(r.shape==(len(d["pred"]),width) and np.isfinite(r).all(),"response")
        loc = d["c"][:,k,None]+d["s"][:,k,None]*(np.arange(width)/width-.5)
        i,b = np.nonzero((d["pred"][:,None]!=0)&(loc>=0)&(loc<LIMITS[j]))
        u = (loc[i,b]-d["hip"][i,k])/d["torso"][i]
        gap = r.max(1)[i]-r[i,b]
        arrays.append((i,np.full_like(i,j),b,u,gap))
    i,j,b,u,gap = (np.concatenate(v) for v in zip(*arrays,strict=True))
    order = np.lexsort((b,j,i))
    require(np.isfinite(u).all() and (gap>=0).all(),"coordinates and response")
    return dict(zip(("i","j","bin","u","gap"),[v[order] for v in (i,j,b,u,gap)],strict=True))


def quadratic(d,g,weights):
    """Hip and trunk stay fixed. Each coordinate enters the regressor at degree <=2."""
    x,h = d["x"],d["h"]
    raw = cpu(x,h,weights)[:,1]
    np.testing.assert_allclose(raw,d["raw"],rtol=1e-10,atol=1e-6)
    same(sign(raw),sign(d["raw"]))
    step = np.eye(16)[8:12,None,:]
    plus = cpu(x+step,h,weights)[:,:,1]
    minus = cpu(x-step,h,weights)[:,:,1]
    linear,quad = (plus-minus)/2,(plus+minus)/2-raw
    i,j = g["i"],g["j"]
    t = g["u"]-x[i,8+j]
    return raw[i]+t*(linear[j,i]+t*quad[j,i])


def choose(i,j,b,loss,radius,direction,pred):
    """All input rows are in canonical order. Never assign a bin to an abstention."""
    n = len(pred)
    key = (i*4+j)*512+b
    require(np.all(np.diff(key)>0) and (i>=0).all() and (i<n).all() and
            (j>=0).all() and (j<4).all() and (b>=0).all() and (b<LENGTHS[j]).all(),
            "axis and bin order")
    require((pred[i]!=0).all() and np.isin(pred,[-1,0,1]).all() and
            np.isin(direction,[-1,0,1]).all() and np.isfinite(loss).all()
            and np.isfinite(radius).all() and (loss>=0).all() and (radius>=0).all(),"candidates")
    rev = direction==-pred[i]
    minimum = np.full(n,np.inf)
    travel = np.full(n,np.inf)
    np.minimum.at(minimum,i[rev],loss[rev])
    np.minimum.at(travel,i[rev],radius[rev])
    win = rev&(minimum[i]==loss)
    idx = np.full(n,len(i))
    np.minimum.at(idx,i[win],np.flatnonzero(win))
    selected = np.full((n,2),-1)
    valid = idx<len(i)
    selected[valid] = np.column_stack([j,b])[idx[valid]]
    same(valid,np.isfinite(travel))
    counts = np.bincount(i*4+j,minlength=n*4).reshape(n,4)
    flipped = np.bincount((i*4+j)[rev],minlength=n*4).reshape(n,4)
    return dict(loss=minimum,radius=travel,selected=selected,counts=counts,flipped=flipped,
                ties=np.bincount(i[win],minlength=n),reverse=rev)


def controls(latest,d):
    """Separate two-view augmentations of the same image, used only for controls."""
    a = table(latest/"blind/pred.npz")["measured"][:,:,4:6,:2]
    same(a[:,0],d["knees"])
    return np.linalg.norm(a[:,1:]-a[:,:1],axis=-1).mean(2)/np.maximum(d["torso"][:,None],1)


def ranked(d,g,z,shift):
    i,j,b = g["i"],g["j"],g["bin"]
    radius = abs(g["u"]-d["x"][i,j+8])
    r = choose(i,j,b,g["gap"],radius,sign(z),d["pred"])
    # For all six signals, smaller values rank earlier for review.
    values = np.column_stack((r["loss"],abs(d["raw"]),d["confidence"],r["radius"],-shift))
    values[d["pred"]==0] = np.nan
    return dict(scores=values,pred=d["pred"],h=d["h"],**r)
