"""Post hoc description of the two prespecified windows. No policy changes.

python -B scripts/mq190_windows.py CAPTURE MEASURE BLIND SCORED PIN NEW_JSON
Decompose changed D outcomes by missing or flipped inputs using sealed predictions.
"""
import argparse
from pathlib import Path

import numpy as np
from mq188_data import require, receipt, same, array, write
from mq188_media import json_at
from mq190_capture import code as captured, ROUTES
from mq190_lock import code as locked
from mq190_measure import code as measured
from mq190_score import code as scored_code
from mq190_stats import partition


def changes(pred,y,s,truth):
    require(s.shape==(2,len(y),2) and pred.shape==(2,len(y),9),"window dimensions")
    same(pred[0,:,:2],pred[1,:,:2])
    c = (pred[0,:,0]==y[:,0]).reshape(-1,2).all(1)
    d = (pred[:,:,2]==y[None,:,0]).reshape(2,-1,2).all(2)
    main,half = s
    common = main*half!=0
    lost = (main!=0)&(half==0)
    added = (main==0)&(half!=0)
    flip = main*half<0
    left = (s!=0).any(2)
    changes = {}
    key = (lost.reshape(-1,4).any(1).astype(int)+2*added.reshape(-1,4).any(1)
           +4*flip.reshape(-1,4).any(1))
    for j,k in enumerate(("unchanged","loss_only","add_only","loss_add","flip_only",
                          "loss_flip","add_flip","all_three")):
        m = key==j
        changes[k] = [int(m.sum()),int((m&d[1]&~d[0]).sum()),int((m&d[0]&~d[1]).sum())]
    same(changes["unchanged"][1:],[0,0])
    same(sum(v[0] for v in changes.values()),len(c))
    same(sum(v[1]-v[2] for v in changes.values()),d[1].sum()-d[0].sum())
    return dict(times=len(c),C=int(c.sum()),D=d.sum(1).tolist(),repairs=(d&~c).sum(1).tolist(),
                harms=(~d&c).sum(1).tolist(),legs=main.size,common=int(common.sum()),
                correct=(s==truth).sum((1,2)).tolist(),wrong=(s==-truth).sum((1,2)).tolist(),
                missing=(s==0).sum((1,2)).tolist(),on_common=((s==truth)&common).sum((1,2)).tolist(),
                lost=int(lost.sum()),lost_correct=int((lost&(main==truth)).sum()),
                added=int(added.sum()),added_correct=int((added&(half==truth)).sum()),
                flips=int(flip.sum()),flips_corrected=int((flip&(half==truth)).sum()),
                no_sign_views=(~left).sum(1).tolist(),pattern=changes)


def windows(capture,measure,blind,scored,pin,path):
    meta = receipt(scored,pin,scored_code())
    p = receipt(blind,meta["parent"],locked())
    a = receipt(measure,p["parent"],measured())
    receipt(capture,a["parent"],captured())
    rows = json_at(capture/"observations.json")
    matches = json_at(scored/"matches.json")
    x = array(measure/"observations.npz")
    z = array(blind/"blind.npz")["pred"]
    y = array(scored/"evaluation.npz")
    result = json_at(scored/"results.json")
    out = dict(posthoc=True,radii=[22,11],strata={})
    for j,name in enumerate(ROUTES):
        masks = partition(rows,matches,name)
        masks.pop("hip_only")
        masks.update(all=np.ones(68,bool),reverse=y["reverse"],same=y["same"])
        for tag,m in masks.items():
            v = m.repeat(2)
            stats = changes(z[j][:,v],y["targets"][v],
                            x["stable"][j,v,:,:2].transpose(1,0,2),y["truth"][v])
            if tag in result["counts"]:
                same(stats["D"],[result["counts"][tag][name]["both"][2],result["half"][tag][name][2]])
            else:
                same(stats["D"][0],result["strata"]["all"][name][tag][2])
            out["strata"].setdefault(tag,{})[name] = stats
        print(name,out["strata"]["aligned"][name]["D"])
    write(path,out)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("capture","measure","blind","scored","pin","path"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    windows(**vars(cli.parse_args()))
