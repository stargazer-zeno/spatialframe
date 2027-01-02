"""Summarize the MQ172 fixed-budget direction comparisons without QA labels.

Called by mq172_audit on verified frame-camera measurements. Returns counts,
paired rates, grouped support and clip-level private tables for both cadences.
"""
import numpy as np
from mq81_data import VIEWS, require

TOL = 1e-7
S = 1e-9


def sign(a, eps):
    return (a > eps).astype(int)-(a < -eps).astype(int)


def setup(z):
    c = sign(z["c"], TOL)
    p = dict(camera=c, hip=c*sign(z["hip_s"], S), shoulder=c*sign(z["shoulder_s"], S),
             image_hip=c*sign(z["hip_image"], S), image_shoulder=c*sign(z["shoulder_image"], S))
    b,g = (z[k+"_b"][:,None] for k in ("hip","shoulder"))
    h,s = z["hip_axis"][:,None],z["shoulder_axis"][:,None]
    base = z["ankle"] & h
    both = base & s
    strong = abs(z["c"]) >= 100
    main = base & strong & (abs(b)>=100)
    frontal, back = z["hip_s"] >= .5,z["hip_s"] <= -.5
    stable = main & s & (abs(g)>=100) & (g*b>0)
    common = main & np.logical_and.reduce([v != 0 for v in p.values()])
    masks = dict(main=main, common=common, front=main & frontal, back=main & back,
                 side=main & ~(frontal|back), stable=stable,
                 side_stable=stable & ~(frontal|back),
                 all_signed=base & (abs(b)>TOL) & (c!=0),
                 spaced12=main & (z["spacing"]>=12),
                 spaced75=main & (z["spacing"]>=.035*2160) & (z["dx"]!=0),
                 close=base & ~main & (abs(b)>TOL) & (c!=0),
                 shoulder_ref=z["ankle"] & s & strong & (abs(g)>=100))
    masks.update({v:main & (np.arange(3)==i) for i,v in enumerate(VIEWS)})
    cos = z["cosine"][:,None]
    for key,m in (("aligned",cos>=np.cos(np.pi/6)),
                  ("twist",(cos<np.cos(np.pi/6)) & (cos>=0)), ("opposed",cos<0)):
        masks[key] = main & both & m
    counts = dict(views=np.ones_like(main),in_frame=z["ankle"],hip_valid=base,
                  shoulder_valid=z["ankle"] & s,both=both,hip_tie=base & (abs(b)<=TOL),
                  camera_tie=base & (c==0), near_camera=base & ~strong,near_body=base & (abs(b)<100),
                  near_any=base & ~main, shoulder_hip_strong=both & (abs(b)>=100) & (abs(g)>=100),
                  shoulder_hip_reverse=both & (abs(b)>=100) & (abs(g)>=100) & (b*g<0),
                  strong_axes=main & s & (abs(g)>=100),reverse=main & s & (abs(g)>=100) & (b*g<0),
                  axis_opposed=both & (cos<0),
                  axis_twist=both & (cos>=0) & (cos<np.cos(np.pi/6)))
    return p,masks,counts,sign(b,TOL),sign(g,TOL)


def summary(m, target, predictions):
    result = {}
    orig = predictions["camera"] == target
    for key,y in predictions.items():
        ok = y == target
        miss = y == 0
        n = lambda mask: int((m & mask).sum())
        result[key] = dict(match=n(ok),wrong=n(~ok & ~miss),empty=n(miss),
                           fixed=n(ok & ~orig),lost=n(~ok & orig),kept=n(ok & orig),
                           wrong_both=n(~ok & ~orig & ~miss),eligible=n(~miss),
                           base_eligible_match=n(orig & ~miss),base_eligible_wrong=n(~orig & ~miss))
        a = result[key]
        require(a["match"]+a["wrong"]+a["empty"] == int(m.sum()) and
                a["match"]-n(orig)==a["fixed"]-a["lost"],"partition")
    return dict(n=int(m.sum()),by_method=result)


def blocks(ids, denominator, event, total):
    d,n = [np.bincount(ids,weights=a.sum(1),minlength=total).astype(int)
           for a in (denominator,event)]
    require((n<=d).all(),"event outside support")
    valid = d>0
    keep = d.sum()>d
    omit = (n.sum()-n[keep])/(d.sum()-d[keep])
    return dict(support=int(sum(valid)),nonzero=int(sum(n>0)),
                mean=float(np.mean(n[valid]/d[valid])) if valid.any() else None,
                leave_one=[float(omit.min()),float(omit.max())] if omit.size else None,
                denominators=d.tolist(),events=n.tolist())


def paired(main,target,methods):
    out = {}
    for name,(i,j) in zip(("left_mid","mid_right","left_right"),((0,1),(1,2),(0,2))):
        use = main[:,i] & main[:,j]
        rows = {}
        for key,all_y in methods.items():
            y = all_y[:,[i,j]]
            missing = (y == 0).any(1)
            n = (y == target).sum(1)
            row = {k:int(sum(use & ~missing & (n==v))) for k,v in
                   (("both",2),("one",1),("neither",0))}
            row["missing"] = int(sum(use & missing))
            require(sum(row.values())==sum(use),"pair partition")
            rows[key] = row
        out[name]=dict(n=int(use.sum()),by_method=rows)
    return out


def aggregate(d,z,stride):
    pred, masks, counts, b,g = setup(z)
    pick = (d["frame"]%stride==0)[:,None]
    sections = {key:summary(m & pick, g if key=="shoulder_ref" else b,pred)
                for key,m in masks.items()}
    base = pick & masks["main"]
    events = {}
    for k,v in pred.items():
        err = (v!=0) & (v!=b)
        events[k] = base, base & err
    err = (pred["hip"]!=b) & (pred["hip"]!=0)
    events["side"]=base & masks["side"], base & masks["side"] & err
    events["stable"]=base & masks["stable"], base & masks["stable"] & err
    events["side_stable"]=base & masks["side_stable"], base & masks["side_stable"] & err
    events["axis_conflict"]=pick & counts["strong_axes"],pick & counts["reverse"]
    events["corrected"]=base,base & (pred["camera"]!=b) & (pred["hip"]==b)
    events["harmed"]=base,base & (pred["camera"]==b) & (pred["hip"]!=b)
    people,clips = {},{}
    for k,(denom,event) in events.items():
        people[k] = blocks(d["subject"],denom,event,13)
        clips[k] = blocks(d["clip"],denom,event,390)
        people[k]["clips"] = {m:clips[k][m] for m in ("support","nonzero","mean")}
    return dict(sections=sections,counts={k:int((v & pick).sum()) for k,v in counts.items()},
                paired=paired(base,b,pred),groups=people),clips
