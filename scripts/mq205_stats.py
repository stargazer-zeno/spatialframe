"""Score prespecified MQ205 comparisons after opening the label archive.

Called by mq205_score. Shapes follow policy, mapping, time, view, question.
"""
import numpy as np
from mq180_stats import uncertainty
from mq190_stats import assignment,membership,groups
from mq205_lock import same,require,TASKS,MODES,ROUTES


def hit(z,y):
    return (z==y)&(z!=0)


def paired(x,baseline):
    require(x.shape==baseline.shape and x.dtype==baseline.dtype==bool,"events")
    return dict(gain=int((x&~baseline).sum()),loss=int((baseline&~x).sum()),
                net=int(x.sum()-baseline.sum()),both=int((x&baseline).sum()),
                neither=int((~x&~baseline).sum()))


def interval(delta):
    require(delta.shape==(130,) and np.isin(delta,[-1,0,1]).all(),"all pairs")
    person = delta.reshape(13,10).sum(1).astype(int)
    pp = 10.*person
    return dict(total=int(person.sum()),per_subject=person.tolist(),
                people=[int((person>0).sum()),int((person==0).sum()),int((person<0).sum())],
                macro_pp=float(pp.mean()),uncertainty=uncertainty(pp))


def classify(y):
    """Count opposite nonzero answers in the two views. Keep boundary rows separate."""
    require(y.ndim==3 and y.shape[1:]==(2,2) and np.isin(y,[-1,0,1]).all(),"comparison")
    tie = (y==0).any((1,2))
    conflict = (y[:,:,0]*y[:,:,1]<0).sum(1)
    return np.where(tie,-1,conflict)


def counts(z,y):
    require(z.shape==y.shape and z.shape[1:]==(2,2),"views")
    ok = hit(z,y)
    both = ok.all(1)
    summary = {}
    for j,key in enumerate(TASKS):
        summary[key] = dict(views=int(ok[:,:,j].sum()),left_right=ok[:,:,j].sum(0).tolist(),
                       correct=int(both[:,j].sum()),missing=int((z[:,:,j]==0).sum()),
                       incomplete=int((z[:,:,j]==0).any(1).sum()))
    missing = (z==0).any((1,2))
    summary.update(all_four=int(both.all(1).sum()),incomplete=int(missing.sum()),
                   missing=int((z==0).sum()),body_failed=int((~both[:,0]&both[:,1]).sum()),
                   camera_failed=int((both[:,0]&~both[:,1]).sum()),both_failed=int((~both.any(1)).sum()),
                   four_wrong=int(((~ok).all((1,2))&~missing).sum()))
    return summary


def section(z,y):
    """Each policy compares the same selected person with the same two axes."""
    require(z.shape==(4,*y.shape),"permutations")
    ok = hit(z,y).all(2)
    wins = ok.all(2)
    out = {key:counts(p,y) for key,p in zip(MODES,z,strict=True)}
    contrasts = {key:paired(wins[0],wins[i]) for i,key in enumerate(MODES) if i}
    tasks = {key:paired(ok[0,:,j],ok[1,:,j]) for j,key in enumerate(TASKS)}
    return dict(n=len(y),methods=out,matched_minus=contrasts,axis_changes=tasks)


def compare(z,y):
    ok = hit(z,y).all(2)
    events = np.concatenate((ok.all(2,keepdims=True),ok),axis=2)
    change = events[0].astype(int)-events[1].astype(int)
    return {k:interval(change[:,j]) for j,k in enumerate(("joint",*TASKS))}


def split(y,strong):
    same(y[:,0,0],y[:,1,0])
    c = classify(y)
    same((c==1)[c>=0],(y[:,0,1]*y[:,1,1]<0)[c>=0])
    same(strong["reverse"]&strong["same"],False)
    same(strong["reverse"]|strong["same"],~strong["other"])
    require((c[strong["reverse"]]==1).all(),"strong reversal")
    return dict(all=np.ones(len(c),bool),zero=c==0,one=c==1,two=c==2,conflict_axes=c>0,
                boundary=c<0,**strong)


def summarize(rows,a,uv,strong,y,h):
    same(h,np.repeat(np.arange(13),10))
    require(a["crossed"].shape==(2,4,130,2,2),"roster")
    matches = [assignment(r,u) for r,u in zip(rows,uv,strict=True)]
    flags = np.array([[membership(m,int(j)) for m,j in zip(matches,ids,strict=True)]
                      for ids in a["ids"]])
    common = split(y,strong)
    result = {}
    for k,name in enumerate(ROUTES):
        z = a["crossed"][k]
        wins = hit(z,y).all((2,3))
        same(wins[0,common["zero"]],wins[1,common["zero"]])
        require(not wins[2:,common["conflict_axes"]].any(),"fixed answers")
        loc = groups(flags[k])
        masks = dict(**common,**loc,aligned_conflict_axes=loc["aligned"]&common["conflict_axes"])
        cases = {key:section(z[:,use],y[use]) for key,use in masks.items()}
        pos = dict(views=int((flags[k]==1).sum()),conflict=int((flags[k]==-1).sum()),
                   uncertain=int((flags[k]==0).sum()))
        detail = []
        for who in range(13):
            mask = h==who
            detail.append([int(t[mask].sum()) for t in wins])
        result[name] = dict(sets=cases,position=pos,by_person=detail,tests=compare(z,y))
    result["primary"] = result["center"]["tests"]["joint"]
    same(result["primary"]["total"],result["center"]["sets"]["all"]["matched_minus"]["swapped"]["net"])
    return result,matches,flags
