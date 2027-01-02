"""Pooled error ranking and whole-person bootstrap for mq202_score.

Smaller scores always rank earlier for review. No score-dependent exclusions.
"""
import numpy as np
from mq202_axes import require, same, METHODS, AXES

SEED = 20270102
REPS = 10000


def pair_points(bad,good):
    """Twice the error-first mass, including ties at positive infinity."""
    a,b = bad[:,None],good[None,:]
    return 2*(a<b)+(a==b)


def auc(scores,error):
    require(error.dtype==bool and scores.shape==error.shape and not np.isnan(scores).any(),"labels")
    if not error.any() or error.all():
        return None
    return float(pair_points(scores[error],scores[~error]).mean()*.5)


def review(x,y,k):
    require(0<k<=len(x) and not np.isnan(x).any() and y.dtype==bool,"review")
    boundary = np.partition(x,k-1)[k-1]
    above,tie = x<boundary,x==boundary
    fraction = float((k-above.sum())/tie.sum())
    found = float(y[above].sum()+fraction*y[tie].sum())
    return dict(budget=k,strict=int(above.sum()),tied=int(tie.sum()),errors=found)


def sample_auc(x,e,h,w):
    """Recount all error/correct pairs under subject multiplicities."""
    n = w.shape[1]
    require(w.ndim==2 and (w>=0).all() and (h>=0).all() and (h<n).all()
            and np.issubdtype(w.dtype,np.integer) and not np.isnan(x).any(),"weights")
    a,b = h[e],h[~e]
    mult = (w@np.bincount(a,minlength=n))*(w@np.bincount(b,minlength=n))
    good = mult>0
    ans = []
    for col in x.T:
        cross = np.zeros((n,n),np.int64)
        np.add.at(cross,(a[:,None],b[None,:]),pair_points(col[e],col[~e]))
        total = ((w@cross)*w).sum(1)
        ans.append(total[good]/(2*mult[good]))
    return np.stack(ans,1),good


def inference(x,e,h):
    same(np.unique(h),np.arange(13))
    draws = np.random.default_rng(SEED).integers(13,size=(REPS,13))
    w = (draws[:,:,None]==np.arange(13)).sum(1)
    leave = 1-np.eye(13,dtype=int)
    weights = np.vstack((np.ones(13,int),leave,w))
    a,ok = sample_auc(x,e,h,weights)
    require(ok[0] and ok[14:].any(),"missing classes")
    point = a[0]
    np.testing.assert_allclose(point,[auc(z,e) for z in x.T],atol=1e-14,rtol=0)
    full = np.full((len(ok),x.shape[1]),np.nan)
    full[ok] = a
    boot = full[14:][ok[14:]]
    leave = full[1:14][ok[1:14]]
    intervals = {}
    for k,key in enumerate(METHODS):
        delta = boot[:,k]-boot[:,1]
        loo = leave[:,k]-leave[:,1]
        intervals[key] = dict(auc=float(point[k]),ci=np.quantile(boot[:,k],[.025,.975]).tolist(),
            delta=float(point[k]-point[1]),delta_ci=np.quantile(delta,[.025,.975]).tolist(),
            leave=[float(loo.min()),float(loo.max())] if len(loo) else None)
    report = dict(seed=SEED,reps=REPS,invalid=REPS-len(boot),leave_invalid=13-len(leave),
                  methods=intervals)
    return report,full


def summarize(r,y,flags):
    pred,x,h = r["pred"],r["scores"],r["h"]
    require(x.shape==(130,6) and y.shape==flags.shape==pred.shape==(130,) and
            np.isin(y,[-1,1]).all() and np.isin(flags,[-1,0,1]).all(),"coverage")
    ok = pred!=0
    require(np.isnan(x[~ok]).all() and not np.isnan(x[ok]).any(),"answered only")
    error = ok&(pred!=y)
    finite = ok&np.isfinite(x[:,0])
    same(finite,r["selected"][:,0]>=0)
    hit = (pred==y).reshape(-1,2)
    pairs = dict(n=len(hit),both=int(hit.all(1).sum()),one=int((hit.sum(1)==1).sum()),
                 neither=int((~hit.any(1)).sum()),incomplete=int((~ok.reshape(-1,2)).any(1).sum()))
    masks = dict(all=np.ones(130,bool),first=np.arange(130)%2==0,second=np.arange(130)%2==1,
                 aligned=flags==1,conflict=flags==-1,uncertain=flags==0,finite=finite,
                 no_flip=ok&~finite)
    masks.update({f"person_{i+1:02d}":h==i for i in range(13)})
    masks.update({key:r["selected"][:,0]==j for j,key in enumerate(AXES)})
    groups = {}
    for name,mask in masks.items():
        v = ok&mask
        stats = {key:auc(x[v,k],error[v]) for k,key in enumerate(METHODS)}
        groups[name] = dict(n=int(mask.sum()),answered=int(v.sum()),errors=int(error[v].sum()),
            missing=int((mask&~ok).sum()),reversible=int((mask&finite).sum()),auc=stats)
    infer,rep = inference(x[ok],error[ok],h[ok])
    reviews = {key:[review(x[ok,j],error[ok],int(ok.sum()*f//100)) for f in (10,20)]
               for j,key in enumerate(METHODS)}
    out = dict(groups=groups,pairs=pairs,review=reviews,inference=infer)
    return out,dict(replicates=rep,error=error,flags=flags,y=y)
