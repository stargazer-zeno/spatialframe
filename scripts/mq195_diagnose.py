"""Post-score description of continuous shifts and clustering of axis conflicts.

python -B scripts/mq195_diagnose.py MQ181 RUN SCORE_PIN NEW_JSON
No routing is fitted. Publish aggregate counts, never per-question identities.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq150_data import array
from mq180_data import require, same, receipt, dump, sign
from mq195_score import code, NAMES
from mq195_check import TAGS, archive, code as locked
from mq195_apply import code as applied, PHOTO


def shifts(raw):
    """Changes before versus after averaging, on a fixed common support."""
    c,g = raw.mean(0)[:,:2].T
    difference = g-c
    require(len(c)>0 and np.all(abs(c)>1e-7) and np.all(abs(g)>1e-7),"common decisions")
    movement = abs(g)<abs(c)
    k = float(c@g/(c@c))
    a = np.linalg.norm(g-k*c)
    b = np.linalg.norm(g-c)
    return dict(n=len(g),pooled_changed=int((sign(c)!=sign(g)).sum()),
                n_smaller=int(movement.sum()),scale=k,
                shift_rms=float(b/np.sqrt(len(g))),residual_rms=float(a/np.sqrt(len(g))),
                frac_aligned=float(1-(a/b)**2) if b else None,
                closest_c_mm=float(abs(c).min()),closest_g_mm=float(abs(g).min()),
                crossing_questions=int((sign(raw[:,:,0])!=sign(raw[:,:,1])).any(0).sum()),
                fold_crossings=int((sign(raw[:,:,0])!=sign(raw[:,:,1])).sum()))


def comparison(group,c,b):
    eligible = c!=b
    x = group[eligible]
    k = np.unique(x)
    w = np.array([sum(b[eligible][x==i]) for i in k],int)
    v = np.array([sum(c[eligible][x==i]) for i in k],int)
    return dict(n=len(c),disagree=int(eligible.sum()),groups=len(k),
                both_right=int((c&b).sum()),both_wrong=int((~c&~b).sum()),
                camera_only=int(v.sum()),body_only=int(w.sum()),
                mixed_groups=int(((w!=0)&(v!=0)).sum()),
                group_net_body_tied_camera=[int((w>v).sum()),int((w==v).sum()),int((w<v).sum())],
                largest_group=int(max(v+w,default=0)))


def run(base,folder,pin,out):
    archive(base)
    p = receipt(folder/"scored",pin,code())
    b = receipt(folder/"blind",p["parent"],locked())
    require(receipt(folder/"apply",b["parent"],applied())["parent"]==PHOTO,"photo source")
    raw = array(folder/"apply/margins.npz")["batch"]
    hits = array(folder/"scored/hits.npz")
    result = {}
    for tag,s in zip(TAGS,(slice(0,67),slice(67,85)),strict=True):
        d = array(base/"panel"/(tag+".npz"))
        t = array(folder/"blind"/(tag+".npz"))["tools"]
        ix = d["main"]
        c,b = (hits[tag][ix,NAMES.index(k),0] for k in ("C","B"))
        require(np.all(t[:,[0,1,6]]!=0),"fixed sample coverage")
        same(c!=b,t[:,0]!=t[:,6])
        subsets = {"eligible":np.ones(len(c),bool)}
        for key in ("category","part"):
            values = d[key][ix]
            for name in np.unique(values):
                subsets[key+"_"+str(name)] = values==name
        result[tag] = dict(magnitude=shifts(raw[:,s]),cases={
            k:comparison(d["group"][ix][use],c[use],b[use]) for k,use in subsets.items()})
        print(tag,result[tag]["magnitude"])
        print("disagreements",result[tag]["cases"]["eligible"])
    dump(out,dict(parent=pin,panels=result))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("base","folder","pin","out"):
        cli.add_argument(name,type=str if name=="pin" else Path)
    run(**vars(cli.parse_args()))
