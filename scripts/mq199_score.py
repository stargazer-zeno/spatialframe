"""Score sealed replacement and joint interventions from MQ199.

python -B scripts/mq199_score.py RUN PRED_PIN MQ198 NEW_DIR
Save all pair outcomes locally and summary files separately.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq190_stats import groups
from mq199_data import scored, json_at
from mq199_apply import (read, receipt, code as applied, table, sources, sign, EVAL, PANEL,
                         seal, same, dump, require, HEADS, J)
from mq199_stats import selection, joints, hit, NAMES, ENDS, paired_grid


def code():
    return applied()+sources("199_stats","199_score")


def evaluate(run,pin,past,out):
    require(receipt(run/"applied",pin,applied())["parent"]==PANEL,"predictions")
    p = read(run/"panel")
    z = table(run/"applied/pred.npz")
    pred = z["pred"]
    same(pred,np.where(p["available"][:,None],sign(z["values"]),0))
    receipt(past/"scored",EVAL,scored())
    d = table(past/"scored/evaluation.npz")
    y,h,ref = d["y"],d["ids"],d["ref"]
    same(h,p["h"][:130:2])
    same(d["flags"][J],p["choices"][:,0])
    old = pred[:130].reshape(65,2,3)
    updated = pred[p["fixed"]].reshape(65,2,3)
    modes = groups(d["flags"][J])
    keep = modes["aligned"]
    same(old[~modes["conflict"]],updated[~modes["conflict"]])
    grid = p["grid"]
    same(np.flatnonzero(keep.repeat(2)),grid[0])
    same(pred[grid[7]],ref[keep].reshape(-1,3))
    gap = abs(z["values"][grid[7]]-d["raw"][keep].reshape(-1,3))
    require(gap.max()<=1e-6,"projection values")
    masks = dict(all=np.ones(65,bool),**modes,**{k:d[k] for k in ("reverse","same","other")})
    rep = selection(updated,old,ref,y,h,masks)
    for k,counts in rep["summary"].items():
        for j,key in enumerate(HEADS):
            stats = counts[key]
            same(stats["gain"]+stats["original"]["both"],stats["loss"]+stats["replaced"]["both"])
            require(stats["recovered"]<=stats["prior_lost"],"matched gains")
    main = rep["summary"]["all"]["C"]
    same(rep["summary"]["conflict"]["B"]["prior_lost"],11)
    former = json_at(past/"scored/results.json")["counts"]["all"]["largest"]["heads"]
    require(all(rep["summary"]["all"][k]["original"]==former[k] for k in HEADS),"old totals")
    attr,credits = joints(grid,pred,y,h)
    targets = y.transpose(0,2,1)
    success = np.stack([hit(q.transpose(0,2,1),targets) for q in (old,updated,ref)])
    outcomes = np.stack([(pred[paired_grid(grid,k)]==y[keep]).all(2) for k in ENDS])
    same(outcomes[0,0],success[0,keep])
    same(outcomes[0,7],success[2,keep])
    same(credits.sum(2),6*(outcomes[:,7].astype(int)-outcomes[:,0]).transpose(0,2,1))
    out.mkdir()
    np.savez(out/"evaluation.npz",success=success,subsets=outcomes,credits=credits,**masks)
    dump(out/"results.json",dict(frozen=HEADS,orders=ENDS,groups=NAMES,
                                selection=rep,projection_gap_mm=float(gap.max())))
    dump(out/"joints.json",attr)
    print("camera",main["macro_pp"],main["uncertainty"])
    for key in HEADS:
        a = rep["summary"]["all"][key]
        print(key,a["original"]["both"],a["replaced"]["both"],a["gain"],a["loss"],a["recovered"])
        print("contribution",key,[r["net"] for r in attr["both"][key]["shapley"].values()])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    a = ArgumentParser(description=__doc__)
    for k in ("run","pin","past","out"):
        a.add_argument(k,type=str if k=="pin" else Path)
    evaluate(**vars(a.parse_args()))
