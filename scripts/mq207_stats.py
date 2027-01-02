"""Report automatic and projection comparisons for mq207_score.

Input axes are method, source, detector policy, flattened endpoint.
Keep source assignment strictly on the evaluation side of the prediction lock.
"""
import numpy as np
from mq190_stats import groups
from mq205_stats import hit,interval
from mq206_stats import POLICIES,compare
from mq207_fit import METHODS,same,require

SCHEMES = ("same","other")


def combine(pred):
    require(pred.ndim==4 and pred.shape[:2]==(5,2) and pred.shape[-1]%2==0 and
            np.isin(pred,[-1,0,1]).all(),"axis shape")
    left = np.arange(pred.shape[-1])%2==0
    p,q = pred.transpose(1,2,0,3)
    both = np.stack((np.where(left,p,q),np.where(left,q,p)),1)
    return both.reshape(both.shape[0],2,5,-1,2)


def summary(z,y,b):
    require(z.shape==(5,len(y),2) and y.shape==(len(b),2),"group")
    methods = {}
    for key,p in zip(METHODS,z,strict=True):
        ok = hit(p,y)
        both = ok.all(1)
        methods[key] = dict(left=int(ok[:,0].sum()),right=int(ok[:,1].sum()),both=int(both.sum()),
                  missing=int((p==0).sum()),four=int((both&b).sum()),
                  flipped=int((p[:,0]*p[:,1]<0).sum()))
    return dict(n=len(y),methods=methods,change=compare(z[1],z[0],y,b))


def masks(e,k):
    loc = groups(e["flags"][int(k==1)])
    rev = np.prod(e["y"][:,:,1],1)<0
    fixed = np.prod(e["heights"][k].reshape(-1,2),1)>0
    return dict(all=np.ones(len(rev),bool),reverse=e["reverse"],same=e["same"],
                other=e["other"],**loc,aligned_reverse=loc["aligned"]&e["reverse"],
                any_reverse=rev,height_fixed_reverse=rev&fixed,strong_fixed=e["reverse"]&fixed)


def report(z,e):
    y = e["y"][:,:,1]
    require(z.shape==(3,2,5,130,2) and y.shape==(130,2),"layout")
    r = {}
    for k,policy in enumerate(POLICIES):
        b = hit(e["body"][k],e["y"][:,:,0]).all(1)
        r[policy] = {}
        for i,scheme in enumerate(SCHEMES):
            v = z[k,i]
            ok = hit(v,y).all(-1)
            d = ok[1].astype(int)-ok[0]
            sets = {name:summary(v[:,m],y[m],b[m]) for name,m in masks(e,k).items()}
            contrasts = {name:interval(ok[1].astype(int)-ok[j]) for j,name in enumerate(METHODS) if j!=1}
            same(contrasts["base"]["total"],sets["all"]["change"]["net"])
            r[policy][scheme] = dict(sets=sets,person=ok.reshape(5,13,10).sum(2).T.tolist(),
                                     tests=contrasts,joint=interval(d*b))
    r["primary"] = r["center"]["other"]["tests"]["base"]
    return r
