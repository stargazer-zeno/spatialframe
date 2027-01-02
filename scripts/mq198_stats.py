"""Summaries of locked automatic versus projected poses for mq198_score.

All counts include rejects. Pairs are indexed by time, then left and right cameras.
"""
import numpy as np
from mq180_stats import uncertainty
from mq188_data import same, require
from mq189_stats import norm, distribution, swaps, PARTS
from mq190_stats import assignment, membership, groups, person_summary
from mq198_lock import HEADS, ROUTES

ALL = ("reference",)+ROUTES


def totals(z,y):
    require(z.shape==y.shape==(len(y),2) and np.isin(y,[-1,1]).all() and
            np.isin(z,[-1,0,1]).all(),"pair labels")
    hit = z==y
    missing = z==0
    return dict(views=int(hit.sum()),ends=hit.sum(0).tolist(),both=int(hit.all(1).sum()),
                one=int((hit.sum(1)==1).sum()),zero=int((~hit.any(1)).sum()),
                missing=int(missing.sum()),incomplete=int(missing.any(1).sum()),
                double_wrong=int((z==-y).all(1).sum()))


def compared(z,base,y,ids):
    new = (z==y).all(1)
    old = (base==y).all(1)
    d = new.astype(int)-old
    common = ((z!=0)&(base!=0)).all(1)
    subjects = np.unique(ids)
    pp = np.array([100*d[ids==h].mean() for h in subjects])
    return dict(n=len(ids),subjects=len(subjects),gain=int((d>0).sum()),loss=int((d<0).sum()),
                common=int(common.sum()),old_common=int(old[common].sum()),new_common=int(new[common].sum()),
                gain_common=int((common&(d>0)).sum()),loss_common=int((common&(d<0)).sum()),
                macro_pp=float(pp.mean()) if len(pp) else None,
                win_tie_loss=[int((pp>0).sum()),int((pp==0).sum()),int((pp<0).sum())])


def cases(z,ref,y,ids,mask):
    out = dict(n=int(mask.sum()),heads={},vs_reference={})
    for j,k in enumerate(HEADS):
        p,t = z[mask,:,j],y[mask,:,j]
        out["heads"][k] = totals(p,t)
        out["vs_reference"][k] = compared(p,ref[mask,:,j],t,ids[mask])
    out["L_C"] = compared(z[mask,:,2],z[mask,:,0],y[mask,:,0],ids[mask])
    return out


def geometry(a,k,ref,mask):
    xy,ok = a["uv"][k,mask],a["joint_ok"][k,mask]
    truth = ref[mask]
    scale = norm(truth[:,:2].mean(1)-truth[:,2:4].mean(1))
    d = norm(xy-truth)
    parts = {}
    for j,name in enumerate(PARTS):
        cut = slice(2*j,2*j+2)
        good = ok[:,cut]
        parts[name] = distribution(d[:,cut][good])
    return dict(views=len(xy),usable=int(a["good"][k,mask].sum()),errors_px=parts,
                rel=distribution((d/scale[:,None])[ok]),swaps=swaps(truth,xy,ok))


def summarize(rows,a,uv,ref,gold,y,ids):
    require(a["pred"].shape==(4,130,3) and ref.shape==y.shape==(65,2,3),"stage")
    same(ids,np.repeat(np.arange(13),5))
    z = a["pred"].reshape(4,65,2,3)
    matches = [assignment(r,p) for r,p in zip(rows,uv,strict=True)]
    masks = dict(all=np.ones(65,bool),**gold)
    same(sum(gold.values()),1)
    result = {"subjects":13,"times":65,"views":130,"per_person":[],"geometry":{},
              "methods":HEADS,"policies":ALL,"counts":{},"location":{},
              "selection":person_summary(rows,matches,a,np.ones(130,bool))}
    for key,m in masks.items():
        result["counts"][key] = {name:cases(p,ref,y,ids,m)
                             for name,p in zip(ALL,[ref,*z],strict=True)}
    flags = []
    for j,k in enumerate(ROUTES):
        f = np.array([membership(m,r["choices"][k][0]) for m,r in zip(matches,rows,strict=True)])
        flags.append(f)
        result["geometry"][k] = geometry(a,j,uv,masks["all"].repeat(2))
        if k=="frame":
            continue
        loc = groups(f)
        same(sum(loc.values()),1)
        result["location"][k] = {key:dict(performance=cases(z[j],ref,y,ids,m),
                measurement=geometry(a,j,uv,m.repeat(2))) for key,m in loc.items()}
    pp = []
    for h in range(13):
        m = ids==h
        times = {k:int((m&mask).sum()) for k,mask in masks.items()}
        record = dict(held=h,times=times,methods={})
        for name,p in zip(ALL,[ref,*z],strict=True):
            v = cases(p,ref,y,ids,m)
            record["methods"][name] = dict(both=[u["both"] for u in v["heads"].values()],
                missing_pairs=v["heads"]["C"]["incomplete"],gain=v["vs_reference"]["C"]["gain"],
                loss=v["vs_reference"]["C"]["loss"])
        u = record["methods"]["largest"]
        pp.append((u["gain"]-u["loss"])*20.)
        result["per_person"].append(record)
    main = result["counts"]["all"]["largest"]["vs_reference"]["C"]
    result["primary"] = dict(**main,uncertainty=uncertainty(np.asarray(pp)))
    same(np.mean(pp),main["macro_pp"])
    return result,matches,np.stack(flags)
