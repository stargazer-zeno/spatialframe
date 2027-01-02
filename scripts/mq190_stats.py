"""Post-lock diagnostics for four person-selection policies on paired camera views.

Imported by mq190_score. All use of projected joints is confined to evaluation.
"""
from collections import Counter
from itertools import combinations

import numpy as np
from mq183_data import boxes
from mq188_data import same
from mq189_capture import SIZE
from mq189_measure import points
from mq189_stats import swaps, norm, iou, totals
from mq190_capture import ROUTES

STRATA = ("aligned","conflict","uncertain")


def assignment(row,ref):
    hip = ref[2:4].mean(0)
    covers,errors = [],{}
    for j,box in enumerate(row["boxes"][1:],1):
        if ((box[:2]<=hip)&(hip<box[2:])).all():
            covers.append(j)
        xy,ok = points(row["joints"][j])
        if ok.all():
            errors[j] = float(norm(xy-ref).mean())
    best = [j for j,e in errors.items() if e==min(errors.values())]
    clear = len(covers)==len(best)==1
    consensus = covers[0] if clear and covers==best else None
    return dict(covers=covers,best=best,errors=errors,disagree=clear and covers!=best,
                consensus=consensus,overflow=row["info"]["people"]>8)


def membership(match,choice):
    if choice in (None,0) or match["overflow"] or match["consensus"] is None:
        return 0
    return 1 if choice==match["consensus"] else -1


def groups(flags):
    z = np.asarray(flags).reshape(-1,2)
    good = (z==1).all(1)
    conflict = (z==-1).any(1)
    return dict(aligned=good,conflict=conflict,uncertain=~(good|conflict))


def person_summary(rows,matches,a,mask):
    idx = np.flatnonzero(mask)
    cohort = [matches[j] for j in idx]
    def histogram(field):
        return dict(Counter(str(len(r[field])) for r in cohort))
    out = dict(images=len(idx),candidates=sum(rows[i]["info"]["people"] for i in idx),
               hip_count=histogram("covers"),minimum_count=histogram("best"),
               disagreements=sum(r["disagree"] for r in cohort),
               consensus=sum(r["consensus"] is not None for r in cohort),policy={})
    choices = []
    for k,policy in enumerate(ROUTES):
        selection = [rows[i]["choices"][policy] for i in idx]
        picked = [v[0] for v in selection]
        choices.append(picked)
        joint = a["joint_ok"][k,idx]
        scores = [rows[i]["joints"][j][l][2] for i,j in zip(idx,picked,strict=True)
                  if j is not None for l in (5,6,11,12,13,14,15,16)]
        item = dict(reasons=dict(Counter(t for j,t in selection)),selected=sum(j is not None for j in picked),
                    valid_joints=int(joint.sum()),complete=int(a["good"][k,idx].sum()),
                    median_score=float(np.median(scores)) if scores else None)
        if k:
            pairs = list(zip(picked,cohort,strict=True))
            item.update(inside=sum(j in m["covers"] for j,m in pairs),
                        unique_hip=sum(j is not None and [j]==m["covers"] for j,m in pairs),
                        unique_min=sum(j is not None and [j]==m["best"] for j,m in pairs),
                        aligned=sum(membership(m,j)==1 for j,m in pairs),
                        conflict=sum(membership(m,j)==-1 for j,m in pairs))
        out["policy"][policy] = item
    out["overlap"] = {}
    for k,l in combinations((1,2,3),2):
        comparable = [(i,j) for i,j in zip(choices[k],choices[l],strict=True) if None not in (i,j)]
        same_box = sum(i==j for i,j in comparable)
        out["overlap"][ROUTES[k]+"_"+ROUTES[l]] = [same_box,len(comparable)-same_box]
    return out


def comparison(pred,ref,mask):
    p = pred[mask.repeat(2)]
    gold = ref[mask.repeat(2)]
    stats = totals(p,gold)
    hit = (p==gold).reshape(-1,2,p.shape[-1]).all(1)
    c,d = hit[:,0],hit[:,2]
    return dict(times=int(mask.sum()),gain=int((d&~c).sum()),loss=int((c&~d).sum()),**stats)


def compact(stats):
    return [stats["times"],*[stats["both"][k] for k in (0,2,3,8)],stats["gain"],stats["loss"],
            stats["common_C"][2],stats["common_C"][8]]


def geometry(raw,k,uv,base,truth,mask):
    view = mask.repeat(2)
    ok = raw["joint_ok"][k,view]
    ref = uv[view]
    measured = raw["uv"][k,view]
    t = truth[view]
    s = raw["stable"][k,view,0,:2]
    prev = base[view]
    overlap = np.empty((len(ref),4))
    bounds = raw["bounds"][k,view,0]
    for j,pts in enumerate(ref):
        overlap[j] = iou(boxes(pts[4:],SIZE)[0],bounds[j])
    active = overlap[ok[:,4:]]
    crossed = []
    for a,b in ((0,1),(2,3)):
        shared = ok[:,4+a]&ok[:,4+b]
        crossed.append([int((iou(bounds[:,a],bounds[:,b])[shared]>0).sum()),int(shared.sum())])
    return dict(legs=s.size,correct=int((s==t).sum()),wrong=int((s==-t).sum()),
                missing=int((s==0).sum()),both_wrong=int((s==-t).all(1).sum()),
                reference_correct=int((prev==t).sum()),reference_missing=int((prev==0).sum()),
                common=int((prev*s!=0).sum()),flipped=int((prev*s<0).sum()),
                lost=int(((prev!=0)&(s==0)).sum()),added=int(((prev==0)&(s!=0)).sum()),
                overlap=int((active>0).sum()),windows=active.size,
                median_iou=float(np.median(active)) if active.size else None,
                cross_joint_overlap=crossed,side=swaps(ref,measured,ok))


def partition(rows,matches,policy):
    choice = [r["choices"][policy][0] for r in rows]
    flags = [membership(m,j) for m,j in zip(matches,choice,strict=True)]
    masks = groups(flags)
    masks["hip_only"] = np.asarray([j in m["covers"] for m,j in zip(matches,choice,strict=True)]).reshape(-1,2).all(1)
    same(sum(masks[k].astype(int) for k in STRATA),1)
    return masks
