"""Paired readout comparisons and reference-only interventions for mq209_score.

Readouts are ordered body, camera. Keep missing answers in every denominator.
"""
import numpy as np
from mq180_stats import uncertainty
from mq205_stats import paired,counts,hit
from mq209_lock import NAMES
from mq209_data import same,sign,require,axes


def interval(delta):
    require(delta.shape==(273,) and np.isin(delta,[-1,0,1]).all(),"paired delta")
    person = delta.reshape(13,21).sum(1)
    pp = person*(100/21)
    return dict(total=int(person.sum()),per_subject=person.tolist(),
                people=[int((person>0).sum()),int((person==0).sum()),int((person<0).sum())],
                macro_pp=float(pp.mean()),uncertainty=uncertainty(pp))


def events(z,y):
    ok = hit(z,y).all(-2)
    return np.concatenate((ok.all(-1,keepdims=True),ok),axis=-1)


def describe(z,y):
    require(z.shape==(7,len(y),2,2) and y.shape==(len(y),2,2),"axes")
    wins = events(z,y)
    methods = {key:counts(p,y) for key,p in zip(NAMES,z,strict=True)}
    changes = {k:paired(wins[0,:,i],wins[1,:,i]) for i,k in enumerate(("joint","body","camera"))}
    views = hit(z,y)
    single = {k:paired(views[0,:,:,i],views[1,:,:,i]) for i,k in enumerate(("body","camera"))}
    return dict(n=len(y),methods=methods,changes=changes,single=single)


def intervene(q,truth,valid,y):
    """Keep the automatic availability mask when replacing a latent factor."""
    d,n,ok = axes(q)
    td,tn,tok = axes(truth)
    require(tok.all() and d.shape==td.shape and d.shape[:-1]==valid.shape,"reference")
    use = ok&valid
    angle = np.rad2deg(np.arccos(np.clip((n*tn).sum(-1)[use],-1.,1.)))
    ref = y[:,:,0]
    def summary(a,b):
        vote = np.where(valid,sign((a*b).sum(-1)),0).reshape(-1,2)
        right = hit(vote,ref)
        return dict(single=int(right.sum()),both=int(right.all(1).sum()),missing=int((vote==0).sum()))
    require(summary(td,tn)["single"]==int(valid.sum()),"truth sign")
    return dict(available=int(valid.sum()),angle_count=int(use.sum()),
                mean_degrees=float(angle.mean()) if len(angle) else None,
                median_degrees=float(np.median(angle)) if len(angle) else None,
                obtuse=int((angle>90).sum()),original=summary(d,n),
                true_axis=summary(d,tn),true_displacement=summary(td,n),
                both_true=summary(td,tn))


def masks(batch,parts):
    return dict(all=np.ones(len(batch),bool),mq198=batch==65,mq205=batch==130,
                mq208=batch==78,**parts)


def report(z,q,truth,valid,y,batch,parts):
    require(z.shape==(7,3,273,2,2) and y.shape==(273,2,2),"panel")
    result = {}
    for k,name in enumerate(("center","largest","projection")):
        v = z[:,k]
        sets = {g:describe(v[:,u],y[u]) for g,u in masks(batch,parts).items()}
        wins = events(v,y)
        delta = wins[0].astype(int)-wins[1]
        tests = {key:interval(delta[:,j]) for j,key in enumerate(("joint","body","camera"))}
        tests["direct_minus_scalar"] = interval(wins[1,:,0].astype(int)-wins[2,:,0])
        tests["direct_minus_old"] = interval(wins[1,:,0].astype(int)-wins[3,:,0])
        tests["geometry_minus_old"] = interval(wins[0,:,0].astype(int)-wins[3,:,0])
        by_person = wins[:,:,0].reshape(7,13,21).sum(2).T.tolist()
        diag = intervene(q[k],truth,valid[k],y)
        same(diag["original"]["both"],sets["all"]["methods"]["geometry"]["body"]["correct"])
        result[name] = dict(sets=sets,tests=tests,person=by_person,intervention=diag)
    result["primary"] = result["center"]["tests"]["joint"]
    return result
