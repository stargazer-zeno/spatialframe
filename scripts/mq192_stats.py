"""Paired evaluation and leg-level direction diagnostics for mq192_score."""
import numpy as np
from mq192_geometry import METHODS, CONTROLS, LINE, require, same


def outcomes(pred,y):
    require(pred.shape==(22,len(y),8) and len(y)%2==0 and y.shape[1:]==(8,),"pair layout")
    require((abs(y)==1).all() and np.isin(pred,[-1,0,1]).all(),"ternary")
    one = pred==y
    both = one.reshape(22,-1,2,8).all(2)
    valid = (pred!=0).reshape(22,-1,2,8).all(2)
    return one,both,valid


def compare(a,b,u,v):
    m = u&v
    return [int(x.sum()) for x in (a,b,~a&b,a&~b,m,m&a,m&b)]


def changes(s,t):
    """Each row compares a control to the central line on the same leg."""
    b = s[LINE]
    rows = []
    for j in CONTROLS:
        a = s[j]
        joint = (a*b)!=0
        rows.append([int(x.sum()) for x in ((a!=0)&~joint,(b!=0)&~joint,joint,
                     (a==-t)&(b==t),(a==t)&(b==-t))])
    return rows


def local(s,t):
    require(s.shape==(6,len(t),2) and np.isin(s,[-1,0,1]).all()
            and t.shape[1:]==(2,) and (abs(t)==1).all(),"leg signs")
    legs = np.stack([(s==t).sum((1,2)),(s==-t).sum((1,2)),(s==0).sum((1,2))],1)
    same(legs.sum(1),t.size)
    def coupling(m):
        a = s[:,m]
        both = (a!=0).all(2)
        wrong = (a==-t[m]).all(2)
        equal = both&(a[:,:,0]==a[:,:,1])
        return dict(views=int(m.sum()),rows=np.stack([x.sum(1) for x in (both,wrong,equal)],1).tolist())
    match = t[:,0]==t[:,1]
    return dict(legs=legs.tolist(),equal=coupling(match),opposite=coupling(~match),
                transition=changes(s,t))


def summarize(out,mask):
    one,h,ok = out
    c = h[0,mask,0]
    d = h[:,mask,2]
    v = ok[:,mask,2]
    def versus(i,j):
        return compare(d[i],d[j],v[i],v[j])
    return dict(n=int(mask.sum()),C=int(c.sum()),D=d[:6].sum(1).tolist(),
                both=v[:6].sum(1).tolist(),single=one[:6,mask.repeat(2),2].sum(1).tolist(),
                C_single=int(one[0,mask.repeat(2),0].sum()),C_both=int(ok[0,mask,0].sum()),
                over_C=compare(c,d[LINE],ok[0,mask,0],v[LINE]),
                actual=[versus(i,LINE) for i in CONTROLS],
                matched=[versus(i,i+1) for i in range(6,16,2)],
                common=d[16:].sum(1).tolist(),common_both=v[16:].sum(1).tolist())


def groups(t,name):
    g = dict(all=t["person"]>=0,reverse=t["reverse"],same=t["same"],
             other=~(t["reverse"]|t["same"]),p0=t["person"]==0,p1=t["person"]==1)
    if name!="reference":
        for k in ("aligned","conflict","uncertain"):
            g[k] = t[name+"_"+k]
        g["not_aligned"] = ~g["aligned"]
        g["reverse_aligned"] = g["aligned"]&g["reverse"]
        g["reverse_not_aligned"] = ~g["aligned"]&g["reverse"]
    return g


def report(pred,s,t,clip,name):
    out = outcomes(pred,t["y"])
    masks = groups(t,name)
    pairs = {k:summarize(out,m) for k,m in masks.items()}
    diag = {k:local(s[:,m.repeat(2)],t["truth"][m.repeat(2)]) for k,m in masks.items()}
    heads = {k:out[1][:6,m].sum(1).tolist() for k,m in masks.items() if k in ("all","reverse")}
    pieces = {}
    for i in np.unique(clip):
        a = summarize(out,clip==i)
        pieces[str(i)] = [a["n"],a["C"],*a["D"],*a["over_C"][2:4],*a["actual"][0][2:4]]
    z = pairs["all"]
    same(np.sum(list(pieces.values()),0),[z["n"],z["C"],*z["D"],*z["over_C"][2:4],*z["actual"][0][2:4]])
    return dict(groups=pairs,local=diag,clips=pieces,heads=heads)


def guide():
    return dict(methods=METHODS,control_ids=CONTROLS,candidate=LINE,
                comparison=["old","line","gain","loss","both_available","old_on_both","line_on_both"],
                legs=["correct","wrong","missing"],coupling=["both_stable","both_wrong","same_sign"],
                transition=["lost","added","shared","fixed","broken"],
                clips=["n","C",*METHODS,"gained_C","lost_C","gained_main","lost_main"])
