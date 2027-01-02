"""Count eight-state paired outcomes and exact permutation contributions.

Called by mq191_score and mq191_reference for already sealed predictions.
"""
from itertools import permutations

import numpy as np
from mq191_input import same, require, FACTORS, NAMES
from mq190_stats import STRATA


def contributions(hit):
    """For each paired time separately, return three integer numerators over six."""
    require(hit.shape[0]==8 and np.isin(hit,[0,1]).all(),"eight binary outcomes")
    v = hit.astype(np.int64)
    nums = np.zeros((3,*v.shape[1:]),np.int64)
    for order in permutations(range(3)):
        i = 0
        for k in order:
            j = i|(1<<k)
            nums[k] += v[j]-v[i]
            i = j
    same(nums.sum(0),6*(v[7]-v[0]))
    return nums


def change(a,b,pa,pb):
    """Earlier and later hit vectors, plus the two availability vectors."""
    both = pa&pb
    return [int((~a&b).sum()),int((a&~b).sum()),int(both.sum()),
            int((a&both).sum()),int((b&both).sum())]


def signs(s,t):
    require(s.shape==(len(t),2,2) and t.shape[1:]==(2,),"paired leg signs")
    a,b = s[:,0],s[:,1]
    joint = (a*b)!=0
    return dict(legs=t.size,correct=(s==t[:,None]).sum((0,2)).tolist(),
                wrong=(s==-t[:,None]).sum((0,2)).tolist(),missing=(s==0).sum((0,2)).tolist(),
                common=int(joint.sum()),common_correct=(((s==t[:,None])&joint[:,None]).sum((0,2))).tolist(),
                fixed=int(((a==-t)&(b==t)).sum()),broken=int(((a==t)&(b==-t)).sum()),
                lost=int(((a!=0)&(b==0)).sum()),added=int(((a==0)&(b!=0)).sum()))


def evaluate(pred,y):
    require(pred.shape==(8,len(y),8) and len(y)%2==0 and y.shape[1:]==(8,),"prediction size")
    require((abs(y)==1).all() and np.isin(pred,[-1,0,1]).all(),"signs")
    one = pred==y
    hit = one.reshape(8,-1,2,8).all(2)
    available = (pred!=0).reshape(8,-1,2,8).all(2)
    effect = contributions(hit)
    same(effect[...,:2],0)
    same(effect[2,...,6],0)
    return dict(one=one,hit=hit,available=available,effect=effect)


def summarize(v,m):
    """Compact C and D summary in the frozen bit order."""
    d = v["hit"][:,m,2]
    ok = v["available"][:,m,2]
    c = v["hit"][0,m,0]
    cp = v["available"][0,m,0]
    return dict(n=int(m.sum()),C=int(c.sum()),D=d.sum(1).tolist(),
                nums=v["effect"][:,m,2].sum(1).tolist(),both=ok.sum(1).tolist(),
                versus_C=[change(c,d[i],cp,ok[i]) for i in (0,1,5,7)],
                vs_main=[change(d[0],d[i],ok[0],ok[i]) for i in (1,2,4,7)],
                shared=change(d[1],d[5],ok[1],ok[5]))


def heads(v,m):
    return dict(single=v["one"][:,m.repeat(2)].sum(1).tolist(),
                paired=v["hit"][:,m].sum(1).tolist(),
                available=v["available"][:,m].sum(1).tolist(),
                nums=v["effect"][:,m].sum(1).tolist())


def compact(r):
    return [r["n"],r["C"],*r["D"],*r["nums"]]


def delta(r):
    c = r["C"]
    z = r["D"]
    return [z[7]-z[0],z[5]-z[1],z[0]-c,z[5]-c,z[7]-c]


def omitted(total,parts):
    if len(parts)<2:
        return None
    values = np.array(delta(total))-np.array([delta(p) for p in parts])
    return np.stack((values.min(0),values.max(0))).T.tolist()


def cohorts(person,reverse,same_group):
    require(person.shape==reverse.shape==same_group.shape and reverse.dtype==same_group.dtype==bool
            and not (reverse&same_group).any(),"group definitions")
    result = dict(all=np.ones(len(person),bool),reverse=reverse,same=same_group,
                  other=~(reverse|same_group))
    for subject in np.unique(person):
        result["p"+str(subject)] = person==subject
    if len(np.unique(person))>2:
        result["unseen_people"] = person>=2
        result["unseen_reverse"] = (person>=2)&reverse
        result["unseen_same"] = (person>=2)&same_group
        result["without_first"] = person!=0
    return result


def counts(pred,y,w,truth,clip,masks,extra=None):
    v = evaluate(pred,y)
    base = {name:summarize(v,m) for name,m in masks.items()}
    parts = {str(i):summarize(v,clip==i) for i in np.unique(clip)}
    same(sum(np.asarray(compact(t)) for t in parts.values()),compact(base["all"]))
    same(sum(np.asarray(compact(base[t])) for t in ("reverse","same","other")),compact(base["all"]))
    details = {}
    if extra:
        details = {name:summarize(v,m) for name,m in extra.items()}
        same(sum(np.asarray(compact(details[k])) for k in STRATA),compact(base["all"]))
    controls = {key:heads(v,masks[key]) for key in ("all","reverse","same","other")}
    diagnostics = {}
    for k,m in {**masks,**(extra or {})}.items():
        use = m.repeat(2)
        info = signs(w[use,:,:2],truth[use])
        a = w[use,:,2]
        ax = (a==y[use,:1]).reshape(-1,2,2).all(1)
        ap = (a!=0).reshape(-1,2,2).all(1)
        info.update(A=ax.sum(0).tolist(),A_available=ap.sum(0).tolist())
        diagnostics[k] = info
    return dict(groups=base,location=details,clips={k:compact(t) for k,t in parts.items()},
                controls=controls,direction=diagnostics,omit_one_clip=omitted(base["all"],list(parts.values())))


def guide():
    return dict(factors=FACTORS,denominator=6,change=["gain","loss","common","old_on_common","new_on_common"],
                versus_C=[0,1,5,7],vs_main=[1,2,4,7],shared=[1,5],
                clips=["n","C"]+["D"+str(i) for i in range(8)]+list(FACTORS),
                omit_one_clip=["7-0","5-1","0-C","5-C","7-C"],heads=NAMES[:-1])
