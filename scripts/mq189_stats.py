"""Describe person selection, identity ambiguity and two-factor paired contrasts.

Imported by mq189_score on sealed records. No substitutions of people or sides.
"""
from collections import Counter
import numpy as np
from mq186_stats import quality
from mq189_measure import points, JOINTS
from mq189_lock import CELLS, ORDER

PARTS = ("shoulder","hip","knee","ankle")


def norm(x):
    return np.linalg.norm(x,axis=-1)


def distribution(values):
    v = np.asarray(values)
    if not v.size:
        return dict(n=0)
    return dict(n=v.size,median=float(np.median(v)),mean=float(v.mean()),maximum=float(v.max()))


def assignment(row,ref):
    j = row["choices"]["largest"][0]
    h = ref[2:4].mean(0)
    items = []
    for i,(p,box) in enumerate(zip(row["joints"],row["boxes"],strict=True)):
        xy,valid = points(p)
        inside = bool(((box[:2]<=h)&(h<box[2:])).all())
        items.append(dict(index=i,n=int(valid.sum()),hip_inside=inside,
                          error=float(norm(xy-ref).mean()) if valid.all() else None))
    chosen = None if j is None else items[j]["error"]
    better = [q["index"] for q in items[1:] if q["error"] is not None
              and chosen is not None and q["error"]<chosen]
    return dict(selected=j,candidates=items,other_better=better,
                outside=None if j is None else not items[j]["hip_inside"])


def swaps(ref,xy,ok):
    normal = norm(xy-ref).reshape(-1,4,2).sum(-1)
    flipped = norm(xy-ref[:,np.arange(8)^1]).reshape(-1,4,2).sum(-1)
    pairs = ok.reshape(-1,4,2).all(-1)
    return dict(comparable=pairs.sum(0).tolist(),swap_closer=((flipped<normal)&pairs).sum(0).tolist(),
                tie=((flipped==normal)&pairs).sum(0).tolist())


def iou(x,y):
    def area(lengths):
        return np.clip(lengths,0,None).prod(-1)
    a,b = x[...,::2],x[...,1::2]
    c,d = y[...,::2],y[...,1::2]
    intersection = area(np.minimum(b,d)-np.maximum(a,c))
    union = area(b-a)+area(d-c)-intersection
    return intersection/np.maximum(1,union)


def location(a,k,mask):
    xy,ok = a["uv"][k,mask],a["joint_ok"][k,mask]
    ref = a["uv"][0,mask]
    d = norm(xy-ref)
    scale = norm(ref[:,:2].mean(1)-ref[:,2:4].mean(1))
    hits = iou(a["bounds"][k,mask,0],a["bounds"][0,mask,0])[ok[:,4:]]
    parts = {}
    for j,key in enumerate(PARTS):
        s = slice(2*j,2*j+2)
        parts[key] = distribution(d[:,s][ok[:,s]])
    return dict(n=len(xy),good=int(a["good"][k,mask].sum()),pixels=parts,
                all_px=distribution(d[ok]),torso_units=distribution((d/scale[:,None])[ok]),
                sides=swaps(ref,xy,ok),iou=distribution(hits),overlap=int((hits>0).sum()))


def people(rows,matches):
    dist,scores = [],[]
    for r in rows:
        scores.append(np.array(r["joints"])[0,JOINTS,2])
        j = r["choices"]["largest"][0]
        if j is not None:
            dist.extend(np.array(r["joints"])[j,JOINTS,2])
    summary = dict(count_histogram=Counter(str(r["info"]["people"]) for r in rows),
                   boxes=sum(len(r["boxes"])-1 for r in rows),
                   full_max=float(np.max(scores)),selected_min=float(min(dist)) if dist else None,
                   identity_confirmed=False,visibility_verified=False)
    for k,subset in (("all",matches),("left",matches[::2]),("right",matches[1::2])):
        summary[k] = dict(images=len(subset),unselected=sum(m["selected"] is None for m in subset),
            outside=sum(m["outside"] is True for m in subset),
            conflict=sum(bool(m["other_better"]) for m in subset),
            alternative_covers_hip=sum(m["outside"] is True and
                any(b["hip_inside"] and b["n"]==8 for b in m["candidates"][1:]) for m in subset),
            complete_boxes=sum(b["n"]==8 for m in subset for b in m["candidates"][1:]))
    return summary


def depth_stats(a,k,mask,window,truth):
    s = a["stable"][k,mask,window,:2]
    ref = a["stable"][0,mask,window,:2]
    z = a["signs"][k,mask,window,:,:2]
    t = truth[mask]
    return dict(**quality(s,t),both_wrong=int((s==-t).all(-1).sum()),
                original=quality(z[:,0],t),reflected=quality(z[:,1],t),
                changed=int((s!=ref).sum()),common=int(((s!=0)&(ref!=0)).sum()),
                opposite=int((s*ref<0).sum()),lost=int(((ref!=0)&(s==0)).sum()))


def totals(pred,ref):
    ok = (pred==ref)
    valid = pred!=0
    def count(x):
        return x.sum(0).tolist()
    def both(x):
        return x.reshape(-1,2,x.shape[-1]).all(1)
    joint = both(valid)
    hit = both(ok)
    return dict(single=count(ok),both=count(hit),available=count(valid),paired=count(joint),
                common_C=count(joint&joint[:,:1]),common_C_hit=count(hit[:,:1]&joint),
                common_hit=count(hit&joint[:,:1]),left=count(ok[::2]),right=count(ok[1::2]))


def effect(pred,ref,pair):
    good = pred==ref
    valid = pred!=0
    if pair:
        good,valid = (x.reshape(4,-1,2,x.shape[-1]).all(2) for x in (good,valid))
    result = {"common_all":valid.all(0).sum(0).tolist()}
    for i,j in ((0,1),(0,2),(1,3),(2,3),(0,3)):
        key = ORDER[i]+"_to_"+ORDER[j]
        result[key] = dict(gain=(~good[i]&good[j]).sum(0).tolist(),
                           loss=(good[i]&~good[j]).sum(0).tolist(),
                           common=(valid[i]&valid[j]).sum(0).tolist())
    z = good.sum(1)
    result["interaction"] = (z[3]-z[2]-z[1]+z[0]).tolist()
    return result


def cross(pred,ref,k):
    p = pred[[CELLS.index((i,j)) for i,j in ((0,0),(k,0),(0,k),(k,k))]]
    return dict(counts={key:totals(x,ref) for key,x in zip(ORDER,p,strict=True)},
                single=effect(p,ref,False),paired=effect(p,ref,True))
