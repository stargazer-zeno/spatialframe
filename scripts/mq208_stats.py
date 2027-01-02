"""Summarize MQ208 after both source model outputs are sealed.

Used by mq208_score. Group by 13 people with six paired observations each.
The only primary estimate compares augmentation with the original camera head.
"""
import numpy as np
from mq180_stats import uncertainty
from mq190_stats import assignment,membership,groups
from mq205_stats import hit,paired,split
from mq206_stats import compare
from mq207_stats import combine,SCHEMES
from mq208_lock import METHODS,ROUTES,require,same


def interval(delta):
    require(delta.shape==(78,) and np.isin(delta,[-1,0,1]).all(),"78 pairs")
    values = delta.astype(int).reshape(13,6).sum(1)
    pp = values*(100/6)
    return dict(total=int(values.sum()),per_subject=values.tolist(),
                people=[int((values>0).sum()),int((values==0).sum()),int((values<0).sum())],
                macro_pp=float(pp.mean()),uncertainty=uncertainty(pp))


def outcomes(c,b,y):
    require(c.shape==b.shape==y.shape[:2] and y.shape[1:]==(2,2),"paired input")
    camera = hit(c,y[:,:,1])
    matched = camera.all(1)&hit(b,y[:,:,0]).all(1)
    swapped = hit(b,y[:,:,1]).all(1)&hit(c,y[:,:,0]).all(1)
    return camera,matched,swapped


def counts(c,b,y):
    camera,good,bad = outcomes(c,b,y)
    return dict(left=int(camera[:,0].sum()),right=int(camera[:,1].sum()),
                both=int(camera.all(1).sum()),missing=int((c==0).sum()),
                incomplete=int((c==0).any(1).sum()),flipped=int((c[:,0]*c[:,1]<0).sum()),
                matched=int(good.sum()),swapped=int(bad.sum()))


def summary(z,b,y):
    require(z.shape==(5,len(y),2),"predictions")
    methods = {name:counts(c,b,y) for name,c in zip(METHODS,z,strict=True)}
    ok = hit(b,y[:,:,0])
    return dict(n=len(y),methods=methods,body=int(ok.all(1).sum()),
                change=compare(z[4],z[0],y[:,:,1],ok.all(1)))


def tests(z,b,y):
    events = [outcomes(c,b,y) for c in z]
    ok = np.array([e[0].all(1) for e in events])
    aug = ok[4].astype(int)-ok[0]
    return dict(augment=interval(aug),joint=interval(events[4][1].astype(int)-events[0][1]),
                by_person=ok.reshape(5,13,6).sum(2).T.tolist(),
                mapping={k:paired(m,s) for k,(_,m,s) in zip(METHODS,events,strict=True)})


def report(rows,a,uv,strong,y,h):
    same(h,np.repeat(np.arange(13),6))
    require(a["camera"].shape==(5,2,2,156) and y.shape==(78,2,2),"roster")
    matches = [assignment(r,u) for r,u in zip(rows,uv,strict=True)]
    flags = np.array([[membership(m,int(j)) for m,j in zip(matches,ids,strict=True)]
                      for ids in a["ids"]])
    common = split(y,strong)
    z = combine(a["camera"])
    result = {}
    for k,route in enumerate(ROUTES):
        loc = groups(flags[k])
        masks = {**common,**loc}
        b = a["pred"][k,:,1].reshape(-1,2)
        original = a["pred"][k,:,0].reshape(-1,2)
        _,m,s = outcomes(original,b,y)
        same(m,hit(a["crossed"][k,0],y).all((1,2)))
        same(s,hit(a["crossed"][k,1],y).all((1,2)))
        same(m[common["zero"]],s[common["zero"]])
        r = dict(three={name:counts(original[mask],b[mask],y[mask]) for name,mask in masks.items()},
                 assignment=interval(m.astype(int)-s),paired=paired(m,s),
                 body_missing=int((b==0).sum()))
        for j,name in enumerate(SCHEMES):
            v = z[k,j]
            sets = {key:summary(v[:,ix],b[ix],y[ix]) for key,ix in masks.items()}
            q = tests(v,b,y)
            same(q["augment"]["total"],sets["all"]["change"]["net"])
            r[name] = dict(sets=sets,tests=q)
        result[route] = r
    result["primary"] = result["center"]["other"]["tests"]["augment"]
    return result,matches,flags,z
