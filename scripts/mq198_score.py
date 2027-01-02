"""Evaluate sealed camera and body decisions for MQ198.

python -B scripts/mq198_score.py STREAM MQ180 MQ197 RUN LOCK_PIN OUTPUT
Read projections, archived labels and held-out predictions only after checking the lock.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq180_check import load
from mq180_data import prepare, dump
from mq188_data import read_panel, CAM, run as history, TRAIN, train
from mq189_capture import PANEL
from mq193_fit import table
from mq198_lock import (code as locked, FIT, ROUTES, params, cpu, decisions, recover,
                        records, sign, same, require, receipt, seal, sources)
from mq198_stats import summarize

close = np.testing.assert_allclose


def code():
    return locked()+[TRAIN]+sources("180_stats","189_stats","190_stats","198_stats","198_score")


def groups(truth):
    strong = (abs(truth)>=100).all((1,2))
    reverse = truth[:,0,0]*truth[:,1,0]<0
    return dict(reverse=strong&reverse,same=strong&~reverse,other=~strong)


def reference(stream,old,prior,roster,p):
    d = read_panel(stream/"panel",PANEL)
    t = np.asarray([r["time"] for r in roster])
    for key in ("subject","clip","frame"):
        same(d[key][t],[r[key] for r in roster])
    for r in roster:
        hits = np.flatnonzero(d["clip"]==r["clip"])
        same(r["time"],hits[len(hits)//2])
    ids,rid = d["subject"][t],d["rows"][t]
    uv = d["uv"].reshape(-1,2,8,2)[t].reshape(130,8,2)
    x,valid,_,_ = prepare(uv,np.ones((130,8),bool))
    same(valid,True)
    fd,aux,arch = load(old/"panel",old/"fit",FIT)
    same(ids,fd["subject"][rid])
    for k in ("clip","frame"):
        same(aux[k][rid],d[k][t])
    same(aux["valid"][rid][:,CAM],True)
    close(x,fd["features"][rid][:,CAM].reshape(130,16),atol=1e-11,rtol=0)
    raw = cpu(x,ids.repeat(2),p).reshape(65,2,3)
    expected = np.concatenate((arch["pred"][rid][:,CAM,2,:],
         table(prior/"identity/scalar.npz")["pred"][rid][:,CAM,1,None]),axis=-1)
    close(raw,expected,atol=1e-6,rtol=1e-10)
    same(sign(raw),sign(expected))
    target = fd["targets"][rid][:,CAM]
    gold = groups(target)
    noise = history(old.parent,"184_noise")/"panel"
    receipt(noise,TRAIN,train())
    ctx = table(noise/"eval.npz")
    same(ctx["target"][rid][:,CAM],target)
    same(ctx["held"][rid][:,CAM],expected[:,:,:2])
    for key in ("reverse","same"):
        same(ctx["sparse_"+key][rid],gold[key])
    return ids,rid,uv,raw,target,gold,float(abs(raw-expected).max())


def failures(z,ref,y,flags,roster,matches):
    out = []
    for i,r in enumerate(roster):
        if (z[i,:,0]==y[i,:,0]).all():
            continue
        out.append(dict(time=r["time"],clip=r["clip"],frame=r["frame"],subject=r["subject"],
                actual=y[i].tolist(),automatic=z[i].tolist(),reference=ref[i].tolist(),
                status=flags[2*i:2*i+2].tolist(),matches=matches[2*i:2*i+2],
                incomplete=bool((z[i,:,0]==0).any()),lost=bool((ref[i,:,0]==y[i,:,0]).all())))
    return out


def score(stream,old,prior,run,pin,out):
    stamp = receipt(run/"blind",pin,locked())
    rows = recover(run/"panel",run/"capture",stamp["parent"])
    roster = records(run/"panel")
    a = table(run/"blind/votes.npz")
    p = params(old,prior)
    same(a["subject"],np.repeat(np.arange(13),10))
    x,v,_,_ = prepare(a["uv"],a["joint_ok"])
    same(x,a["x"])
    same(v,a["good"])
    z = cpu(x,a["subject"],p)
    close(z,a["raw"],atol=1e-6,rtol=1e-10)
    same(decisions(z,v),a["pred"])
    ids,rid,uv,raw,target,gold,gap = reference(stream,old,prior,roster,p)
    ref,y = sign(raw),sign(target[:,:,[0,1,0]])
    result,matches,flags = summarize(rows,a,uv,ref,gold,y,ids)
    j = ROUTES.index("largest")
    failed = failures(a["pred"][j].reshape(65,2,3),ref,y,flags[j],roster,matches)
    same(65-len(failed),result["counts"]["all"]["largest"]["heads"]["C"]["both"])
    result["check"] = dict(archived_scores=int(raw.size),max_gap_mm=gap,
                          automatic_scores=int(z.size),max_device_gap_mm=float(abs(z-a["raw"]).max()))
    out.mkdir()
    dump(out/"failures.json",failed)
    dump(out/"results.json",result)
    dump(out/"matches.json",matches)
    np.savez(out/"evaluation.npz",ids=ids,rid=rid,uv=uv,raw=raw,ref=ref,target=target,
             flags=flags,y=y,**gold)
    print(result["primary"])
    print(result["check"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("stream","old","prior","run","pin","out"):
        parser.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(parser.parse_args()))
