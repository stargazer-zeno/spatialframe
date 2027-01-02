"""Lock decisions for all people and automatic policies without reference inputs.

python -B scripts/mq200_lock.py CAPTURE PIN MQ198 MQ180 MQ197 NEW_OUTPUT
The person selector is already sealed. Subject indexing only selects the held fold.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq180_data import prepare
from mq189_measure import points
from mq193_fit import table
from mq198_lock import (params,cpu,decisions,HEADS,ROUTES as LEGACY,code as previous)
from mq200_capture import (code as captured,POSE,TEXTS,ROUTES,require,receipt,sources,
    validate,json_at,poses,arm,policy,SIZE,same,dump,seal)

BLIND = "98a92137e0b9aab01600066d3d30e0082edfa75a21a5bfb5aed1031e1b559382"


def code():
    return captured()+previous()+[BLIND]+sources("200_lock")


def selected(rows,cap,pin):
    require(receipt(cap,pin,captured())["parent"]==POSE,"capture")
    config = json_at(cap/"config.json")
    same(config["texts"],TEXTS)
    ids,trace,confidence = [],[],[]
    for i,row in enumerate(rows):
        f = table(cap/f"{i:03d}.npz")
        r = json_at(cap/f"{i:03d}.json")
        require(r["number"]==i and row["sha"]==r["sha"],"input identity")
        logits = f["logits"]
        require(len(logits)==len(row["boxes"])-1,"number of crops")
        validate((f["image"],f["text"],r["scale"]),logits)
        upper = [arm(q,SIZE) for q in row["joints"][1:]]
        require(upper==r["upper"],"arm score")
        choices = policy(row["choices"],upper,logits)
        require(r["choices"]==choices,"selection")
        trace.append(choices)
        ids.append([choices[k][0] for k in ROUTES])
        confidence.append(logits)
    return np.asarray(ids),trace,np.vstack(confidence)


def map_choices(indices,n):
    require(indices.ndim==2 and n.shape==(len(indices),) and (indices>0).all()
            and (indices<=n[:,None]).all() and np.issubdtype(indices.dtype,np.integer),"one-based selection")
    return (indices-1+(n.cumsum()-n)[:,None]).T


def lock(cap,pin,past,old,prior,out):
    v = code()
    rows = poses(past)
    ids,trace,logits = selected(rows,cap,pin)
    counts = np.array([len(r["boxes"])-1 for r in rows])
    index = map_choices(ids,counts)
    who = np.repeat(np.arange(130)//10,counts)
    xy,ok = map(np.stack,zip(*(points(q) for r in rows for q in r["joints"][1:]),strict=True))
    x,valid,_,_ = prepare(xy,ok)
    raw = cpu(x,who,params(old,prior))
    pred = decisions(raw,valid)
    chosen = pred[index]
    require(receipt(past/"blind",BLIND,previous())["parent"]==POSE,"legacy heads")
    a = table(past/"blind/votes.npz")
    gap = 0.
    for k in ("largest","central","first"):
        old_id = LEGACY.index(k)
        use = index[ROUTES.index(k)]
        same(a["subject"],who[use])
        same(a["uv"][old_id],xy[use])
        same(a["good"][old_id],valid[use])
        same(a["pred"][old_id],pred[use])
        gap = max(gap,float(abs(a["raw"][old_id]-raw[use]).max()))
    require(gap<=1e-6,"historical baseline")
    out.mkdir()
    np.savez(out/"pred.npz",counts=counts,index=index,who=who,points=xy,valid=valid,
             raw=raw,pred=pred,chosen=chosen,ids=ids,logits=logits)
    dump(out/"choices.json",trace)
    stats = dict(heads=HEADS,policies=ROUTES,views=len(rows),people=len(pred),complete=int(valid.sum()),
                 scalar_predictions=int(raw.size),baseline_scores=3*130*3,max_gap_mm=gap,
                 valid_selected=valid[index].sum(1).tolist(),vectors=chosen.shape)
    dump(out/"work.json",stats)
    print(stats)
    seal(out,v,parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("cap","pin","past","old","prior","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    lock(**vars(cli.parse_args()))
