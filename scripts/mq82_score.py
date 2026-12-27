"""Score frozen MQ82 paths, coverage, exposure and coupled reference uncertainty.

python -B scripts/mq82_score.py DATA FIT NEW
Scores all 242 transfer answers and only available intermediate references.
"""
import argparse
from pathlib import Path

import numpy as np
import mq82_fit as fit
import mq82_model as model
from mq8_data import dump,digest
from mq61_score import array
from mq77_inputs import seal, MODELS
from mq77_policy import require
from mq77_factor import compare

KEYS = "a4173b32379a4dc565803fb3ed1c8024ac1db2c507f83b0b258ba128f3f85a4c"
FIT = "974883da35d8418e49b9bf9075cab996b4e1ea1b2ef79116f4adbf983ae3f73d"


def components(path,y,h):
    a,b = path.T
    require(np.isin(a*b*y*h,(-1,1)).all(),"binary components")
    action = a==y*h
    ident = b==h
    good,bad = action & ident, ~action & ~ident
    require(np.array_equal(good|bad,a*b==y),"composition")
    return dict(n=len(a),both=int(good.sum()),cancel=int(bad.sum()),
                wrong_action=int((ident & ~action).sum()),wrong_id=int((action & ~ident).sum()),
                action=int(action.sum()),identity=int(ident.sum()),hits=int((good|bad).sum()))


def joint_delta(left,right,y,h,strict):
    def matches(z):
        return ((z[:,0]==y*h)&(z[:,1]==h)).astype(int), ((z[:,0]==-y*h)&(z[:,1]==-h)).astype(int)
    l,la = matches(left)
    r,ra = matches(right)
    delta = l-r
    jump = la-ra-delta
    base = int(delta.sum())

    def limits(values,k):
        pos = np.sort(np.maximum(values,0))[::-1]
        neg = np.sort(np.minimum(values,0))
        return [base+int(neg[:k].sum()),base+int(pos[:k].sum())]

    ranges = {str(k):limits(jump,k) for k in (1,5,10,len(y))}
    ranges["nonstrict_only"] = limits(jump[~strict],len(y))
    return dict(net=base,changes_two=int((abs(jump)==2).sum()),ranges=ranges)


def supplied(d):
    a,h,p = d["a"],d["h"],d["pose"]
    orig = np.stack([a[:,2],h[:,2]],axis=1)
    require(np.isin(orig,[-1,1]).all(),"original paths")
    y,r = d["y"],d["ref"]
    final = orig.prod(1)
    alternatives = ((a[:,:2]==-orig[:,0,None]).any(1) &
                    (np.column_stack((h[:,:2],p))==-orig[:,1,None]).any(1))
    use = (p!=0)
    flip = (p==-orig[:,1]) & (a[:,:2]==-orig[:,0,None]).any(1)
    revised = orig*np.where(flip,-1,1)[:,None]
    require(not (flip & ~alternatives).any() and np.array_equal(final,revised.prod(1)),
            "action support")
    fixed = np.column_stack([final*p,p])
    old_wrong = (orig[:,1]!=r) & (final==y)
    old_right = (orig[:,1]==r) & (final==y)
    rows = {}
    for k,mask in [("all",np.ones(len(y),bool)),("common",use),("strict",use&d["strict"])]:
        def table(z):
            return components(z[mask],y[mask],r[mask])
        def count(m):
            return int((mask&m).sum())
        rows[k] = dict(original=table(orig),switch=table(revised),nouns=len(set(d["noun"][mask])),
                       opposite=count(alternatives),recoverable=count(old_wrong&alternatives),
                       switched=count(flip),fixed_errors=count(flip&old_wrong),
                       created_errors=count(flip&old_right),
                       bounds=joint_delta(revised[mask],orig[mask],y[mask],r[mask],d["strict"][mask]))
        if k!="all":
            rows[k]["backsolve"] = table(fixed)
    return rows


def summary(q, visible, scores, train):
    ix = visible["use"]
    y, r, group = scores["y"],scores["ref"],scores["noun"]
    keep = r[ix]!=0
    take = ix[keep]
    require(len(take)==114 and set(group).isdisjoint(train["noun"]),"support")
    d = dict(n=len(y),nouns=len(set(group)),covered=len(ix),labeled=len(take),
             coverage_by_count=[int((scores["counts"]==j).sum()) for j in (0,1,2)],
             direct=int((scores["direct"]==y).sum()),
             fallback_correct=int(((visible["fallback"]==y)&(visible["fallback"]!=0)).sum()),
             source=components(np.stack([np.sign(train["a"].mean(1)),train["p"]],axis=1),
                               train["y"],train["h"]))
    d["source_nouns"] = len(set(train["noun"]))
    d["path_nouns"] = len(set(group[take]))
    full, paths = {},{}
    rows = {}
    for k in fit.POLICIES:
        path = q[k]
        pred = np.tile(visible["fallback"][:,None],(1,len(fit.SCHEDULES)))
        pred[ix] = path.prod(2)
        require(np.isin(pred,[-1,1]).all(),"coverage")
        if k=="A":
            np.testing.assert_array_equal(pred[:,0],scores["baseline"])
        full[k] = pred[:,0]==y
        paths[k] = path[keep,0]
        strict = scores["strict"][take]
        hit = pred==y[:,None]
        rows[k] = dict(all=hit.sum(0).tolist(),dual=hit[ix].sum(0).tolist(),
                       matched=components(paths[k],y[take],r[take]),
                       strict=components(paths[k][strict],y[take][strict],r[take][strict]),
                       noun_macro=float(np.mean([full[k][group==t].mean() for t in sorted(set(group))])))
    d["policies"] = rows
    d["against"] = {}
    for k in ("A","I","J","T","F","O","P"):
        left,right = paths["R"],paths[k]
        a,b = (z[:,1]==r[take] for z in (left,right))
        l,rhs = (z.prod(1)==y[take] for z in (left,right))
        d["against"][k] = dict(full=compare(full["R"],full[k],group),
            both=compare(a&l,b&rhs,group[take]),
            sensitivity=joint_delta(left,right,y[take],r[take],strict),
            changed_same=int(((l==rhs)&(a!=b)).sum()))
    checks = dict(gain=all(d["against"][k]["full"]["net"]>=3 for k in ("A","I","J","T","F")),
                  process=all(d["against"][k]["both"]["net"]>0 for k in ("A","I","J","T")),
                  interval=d["against"]["A"]["full"]["ci"][0]>0,
                  robust=d["against"]["A"]["sensitivity"]["ranges"]["5"][0]>0,
                  order=min(rows["R"]["all"][1:])>=rows["A"]["all"][0])
    d.update(checks=checks,pass_all=all(checks.values()))
    return d

def run(root,trained,out):
    seal(root/"inputs",fit.INPUTS)
    key = seal(root/"keys",KEYS)
    cfg = seal(trained,FIT)
    require(cfg["inputs"]==key["inputs"]==fit.INPUTS and
            cfg["model"]==digest(Path(model.__file__)) and
            cfg["fit"]==digest(Path(fit.__file__)),"frozen code")
    result = {}
    for name in MODELS:
        d = summary(array(trained/f"{name}_pred.npz"),array(root/"inputs"/f"{name}_transfer.npz"),
                    array(root/"keys"/f"{name}_score.npz"),array(root/"inputs"/f"{name}_source.npz"))
        d["supplied"] = supplied(array(root/"keys"/f"{name}_supplied.npz"))
        result[name] = d
        print(name,{k:v["all"] for k,v in d["policies"].items()})
        print({k:(v["matched"]["both"],v["matched"]["cancel"]) for k,v in d["policies"].items()})
        print(d["against"]["A"]["full"],d["checks"])
        print(d["supplied"]["common"])
    dump(out,dict(models=result,fit=FIT,proceed=all(v["pass_all"] for v in result.values())))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","trained","out"):
        cli.add_argument(name,type=Path)
    run(**vars(cli.parse_args()))
