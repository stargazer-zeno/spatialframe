"""Recompute all MQ206 fits from unstandardized CPU moments for mq206_score.

Input arrays include sealed automatic predictions and the MQ180 archive.
Check coefficients, all held-out three-camera scores and all automatic scores.
"""
import numpy as np
from mq180_check import columns,load
from mq206_fit import (code as trained,inputs,receipt,CROSS,FIT,VIEWS,table,prepare,sign,
                       same,require,sources)


def moments(x,y):
    require(x.shape[:-1]==y.shape and x.ndim==2 and len(y)>0,"moments")
    return len(y),x.sum(0),y.sum(),x.T@x,x.T@y


def recompute(parts):
    n,s,t,g,h = (sum(group) for group in zip(*parts,strict=True))
    centered = g-np.outer(s,s)/n
    sd = np.sqrt(np.maximum(0,np.diag(centered)/n))
    sd[sd<1e-8] = 1.
    w = np.linalg.solve(centered+n*.001*np.diag(sd**2),h-s*(t/n))
    return s/n,sd,w,t/n


def check(a,b):
    np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-10)
    same(sign(a),sign(b))
    return float(abs(a-b).max())


def verify(old,cross,path,pin):
    require(receipt(path,pin,trained())["parent"]==CROSS,"lock")
    f = table(path/"fitted.npz")
    d,a = inputs(old,cross)
    rows,aux,archive = load(old/"panel",old/"fit",FIT)
    same(rows["subject"],d["subject"])
    same(f["who"],a["subject"])
    same(f["valid"],a["good"])
    same(f["body"],a["pred"][:,:,1])
    same(f["pred"],np.where(f["valid"],sign(f["raw"]),0))
    same(f["pred"][2],a["pred"][:,:,0])
    phi = columns(a["x"])
    ids = d["subject"]
    blocks = {}
    for h in range(13):
        use = (ids==h)&d["complete"]
        for v in range(3):
            blocks[h,v] = moments(columns(d["features"][use,v]),d["targets"][use,v,0])
    auto = np.full_like(f["raw"],np.nan)
    original = np.full_like(d["targets"][:,:,0],np.nan)
    for h in range(13):
        test = f["who"]==h
        kept = ids==h
        for m,cols in enumerate(((0,1),(1,2),(0,1,2))):
            require(cols==VIEWS[m],"view set")
            sample = [p for (k,v),p in blocks.items() if k!=h and v in cols]
            same(sum(p[0] for p in sample),int((~kept&d["complete"]).sum())*len(cols))
            mu,sd,w,b = recompute(sample)
            for key,value in zip(("mean","scale","coef","intercept"),(mu,sd,w*sd,b),strict=True):
                np.testing.assert_allclose(f[key][h,m],value,rtol=1e-8,atol=1e-6)
            auto[m][:,test] = (phi[:,test]-mu)@w+b
            if m==2:
                original[kept] = (columns(d["features"][kept])-mu)@w+b
    original[~rows["good"]] = 0
    audit = dict(models=39,automatic=int(auto.size),historical=int(original.size),
                 automatic_gap_mm=check(auto,f["raw"]),
                 historical_gap_mm=check(original,archive["pred"][:,:,1,0]),
                 control_gap_mm=check(f["raw"][2],a["raw"][:,:,0]))
    return f,a,d,aux,archive,audit


def predict(f,x,who):
    """Apply locked weights to post-lock projection controls."""
    u = columns(x)
    require(u.shape==(len(who),152),"projected design")
    z = (u[:,None,:]-f["mean"][who])/f["scale"][who]
    return ((z*f["coef"][who]).sum(2)+f["intercept"][who]).T
