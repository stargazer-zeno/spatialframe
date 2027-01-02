"""Paired training-side comparisons for MQ173. Called by the sealed scorer.

Inputs are frozen decisions and whitelisted training references. Public
outputs contain aggregate counts only. Correctness is never an input feature.
"""
import numpy as np
from mq77_policy import require
from mq173_geometry import METHODS

SEED=20270102


def pair(a,b):
    """a is the intervention and b the reference, on identical rows."""
    fix=(a&~b).sum(0)
    harm=(b&~a).sum(0)
    return dict(fixed=fix.tolist(),lost=harm.tolist(),net=(fix-harm).tolist())


def interval(a,b,group):
    _,ix=np.unique(group,return_inverse=True)
    n=int(max(ix))+1
    t=np.zeros((n,3),int)
    np.add.at(t,ix,a.astype(int)-b.astype(int))
    counts=np.bincount(ix)
    draws=np.random.default_rng(SEED).integers(n,size=(10000,n))
    scores=t[draws].sum(1)/counts[draws].sum(1)[:,None]
    return (100*np.quantile(scores,[.025,.975],axis=0).T).tolist()


def section(x,y,m):
    tools=x["tools"][m]
    out=x["answer"][m]
    target=y[m,None]
    hit=out==target[:,:,None]
    live=tools!=0
    agree=tools==target
    result={}
    for j,key in enumerate(METHODS):
        true=hit[:,j]
        covered=live[:,j]
        raw=agree[:,j]
        require((true[covered]==raw[covered,None]).all(),"changed tool")
        result[key]=dict(covered=int(sum(covered)),correct_tool=int(sum(raw)),
                         wrong_tool=int(sum(covered&~raw)),calls=int(2*sum(~covered)),
                         correct=true.sum(0).tolist(),empty=(out[:,j]==0).sum(0).tolist(),
                         vs_full=pair(true,hit[:,0]))
    for name,k in (("direct","direct"),("markers","fallback")):
        h=x[k][m]==target
        result[name]=dict(correct=h.sum(0).tolist(),empty=(x[k][m]==0).sum(0).tolist(),
                          vs_full=pair(h,hit[:,0]))
    contrasts={}
    for a,b in (("body","image"),("body","camera"),("body","facing"),("body","old"),
                ("image","camera"),("old2d","old"),("camera","old"),("image","old2d")):
        i,j=METHODS.index(a),METHODS.index(b)
        common=live[:,i]&live[:,j]
        swap=common & (tools[:,i]!=tools[:,j])
        r=pair(hit[:,i],hit[:,j])
        r.update(common=int(sum(common)),opposite=int(sum(swap)),
                 joint_gain=int(sum(swap&agree[:,i])),joint_loss=int(sum(swap&agree[:,j])),
                 joint_error=int(sum(common&~agree[:,i]&~agree[:,j])),
                 only_first=int(sum(live[:,i]&~live[:,j])),
                 only_second=int(sum(~live[:,i]&live[:,j])),
                 both_missing=int(sum(~live[:,i]&~live[:,j])))
        require(r["joint_gain"]+r["joint_loss"]==r["opposite"],"binary reversals")
        contrasts[a+"_vs_"+b]=r
    return dict(n=int(sum(m)),groups=len(set(x["group"][m])),methods=result,contrasts=contrasts)


def evaluate(x,y,base):
    scopes=dict(all=np.ones(len(y),bool),accepted=x["accepted"],prior_fallback=~x["accepted"],
                foot=x["part"]=="foot",leg=x["part"]=="leg",one=x["people"]==1,
                multiple=x["people"]>1,torso=x["torso"],no_torso=~x["torso"])
    scopes.update({k:x["category"]==k for k in ("person","board","step")})
    scopes.update({k:x["bins"]==k for k in ("front","back","side","mixed","missing")})
    sections={k:section(x,y,m) for k,m in scopes.items()}
    hit=x["answer"]==y[:,None,None]
    delta=interval(hit[:,METHODS.index("body")],hit[:,METHODS.index("image")],x["group"])
    totals={k:(base+v["vs_full"]["net"]).tolist() for k,v in sections["all"]["methods"].items()}
    return dict(models=["q4","q8","iv"],sections=sections,correct609=totals,
                bootstrap=dict(seed=SEED,draws=10000,body_minus_image_pp=delta))
