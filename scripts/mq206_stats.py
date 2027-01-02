"""MQ206 paired comparisons after the automatic prediction lock.

Used by mq206_score. Inputs are signs in original left/right view order.
"""
import numpy as np
from mq190_stats import groups
from mq205_stats import hit,paired,interval
from mq206_fit import same,require

METHODS = ("same","other","original","height")
POLICIES = ("center","largest","projection")


def combine(pred,height):
    """Route only for scoring. Left-middle, middle-right, then all-camera."""
    require(pred.ndim==3 and pred.shape[0]==3 and pred.shape[1:]==height.shape and
            pred.shape[2]%2==0 and np.isin(pred,[-1,0,1]).all() and
            np.isin(height,[-1,0,1]).all(),"predictions")
    left = np.arange(pred.shape[2])%2==0
    ans = np.stack((np.where(left,pred[0],pred[1]),np.where(left,pred[1],pred[0]),
                    pred[2],height),axis=1)
    return ans.reshape(len(height),4,-1,2)


def compare(cur,base,y,body_ok):
    x,z = hit(cur,y),hit(base,y)
    a,b = x.all(1),z.all(1)
    return dict(**paired(a,b),changed_views=int((cur!=base).sum()),
                changed_times=int((cur!=base).any(1).sum()),
                gain_views=int((x&~z).sum()),loss_views=int((~x&z).sum()),
                changed_both_fail=int(((cur!=base).any(1)&~a&~b).sum()),
                joint_net=int((a&body_ok).sum()-(b&body_ok).sum()))


def summary(z,y,body_ok):
    require(z.shape==(4,len(y),2) and y.shape==(len(body_ok),2),"group")
    methods = {}
    for key,p in zip(METHODS,z,strict=True):
        ok = hit(p,y)
        both = ok.all(1)
        methods[key] = dict(left=int(ok[:,0].sum()),right=int(ok[:,1].sum()),both=int(both.sum()),
                  incomplete=int((p==0).any(1).sum()),missing=int((p==0).sum()),
                  four=int((both&body_ok).sum()),flipped=int((p[:,0]*p[:,1]<0).sum()))
    return dict(n=len(y),methods=methods,change=compare(z[1],z[0],y,body_ok),
                vs_height={key:compare(z[k],z[3],y,body_ok) for k,key in enumerate(METHODS[:3])})


def report(z,body,y,flags,parts):
    require(z.shape==(3,4,130,2) and body.shape==(3,130,2)
            and y.shape==(130,2,2) and flags.shape==(2,260),"layout")
    result = {}
    camera = y[:,:,1]
    for k,name in enumerate(POLICIES):
        b = hit(body[k],y[:,:,0]).all(1)
        ok = hit(z[k],camera).all(2)
        d = ok[1].astype(int)-ok[0]
        loc = groups(flags[1 if k==1 else 0])
        masks = dict(all=np.ones(130,bool),**parts,**loc,
                     aligned_reverse=loc["aligned"]&parts["reverse"])
        sets = {key:summary(z[k][:,m],camera[m],b[m]) for key,m in masks.items()}
        tests = interval(d)
        same(tests["total"],sets["all"]["change"]["net"])
        result[name] = dict(sets=sets,person=ok.reshape(4,13,10).sum(2).T.tolist(),test=tests,
                            joint=interval(d*b))
    result["primary"] = result["center"]["test"]
    return result
