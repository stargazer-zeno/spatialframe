"""Evaluate sealed camera and body decisions for MQ208.

python -B scripts/mq208_score.py STREAM MQ180 MQ197 MQ207 RUN LOCK_PIN OUTPUT
Read projections, archived labels and held-out predictions only after checking the lock.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq180_check import load
from mq180_data import prepare, dump
from mq188_data import read_panel, CAM, run as history, TRAIN, train
from mq189_capture import PANEL
from mq188_media import json_at
from mq193_fit import table
from mq208_lock import (code as locked, FIT, params, cpu, decisions, recover,
                        records, inputs, cross, sign, same, require, receipt, seal, sources,
                        weights, automatic, predict)
from mq208_stats import report

close = np.testing.assert_allclose


def code():
    return locked()+[TRAIN]+sources("180_stats","189_stats","190_stats","205_stats","206_stats","207_stats","208_stats","208_score")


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
    uv = d["uv"].reshape(-1,2,8,2)[t].reshape(156,8,2)
    x,valid,_,_ = prepare(uv,np.ones((156,8),bool))
    same(valid,True)
    fd,aux,arch = load(old/"panel",old/"fit",FIT)
    same(ids,fd["subject"][rid])
    for k in ("clip","frame"):
        same(aux[k][rid],d[k][t])
    same(aux["valid"][rid][:,CAM],True)
    close(x,fd["features"][rid][:,CAM].reshape(156,16),atol=1e-11,rtol=0)
    raw = cpu(x,ids.repeat(2),p).reshape(78,2,3)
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


def score(stream,old,prior,tangent,run,pin,out):
    stamp = receipt(run/"blind",pin,locked())
    rows = recover(run/"panel",run/"capture",stamp["parent"])
    roster = records(run/"panel")
    a = table(run/"blind/votes.npz")
    p = params(old,prior)
    same(a["subject"],np.repeat(np.arange(13),12))
    recovered,why = inputs(rows)
    require(json_at(run/"blind/reasons.json")==why,"reason trace")
    for key,t in recovered.items():
        same(a[key],t)
    same(cross(a["pred"]),a["crossed"])
    x,v,_,_ = prepare(a["uv"],a["joint_ok"])
    same(x,a["x"])
    same(v,a["good"])
    z = cpu(x,a["subject"],p)
    close(z,a["raw"],atol=1e-6,rtol=1e-10)
    same(decisions(z,v),a["pred"])
    expected = predict(weights(tangent),x,a["subject"])
    close(expected,a["scores"],atol=1e-6,rtol=1e-10)
    same(sign(expected),sign(a["scores"]))
    same(automatic(expected,v),a["camera"])
    ids,rid,uv,raw,target,gold,gap = reference(stream,old,prior,roster,p)
    y = sign(target[:,:,[1,0]])
    result,matches,flags,routed = report(rows,a,uv,gold,y,ids)
    assigned = routed[0,1]
    wins = ((assigned==y[:,:,1])&(assigned!=0)).all(-1)
    failed = [dict(time=r["time"],frame=r["frame"],clip=r["clip"],subject=r["subject"],
                   camera_target=y[i,:,1].tolist(),predictions=assigned[:,i].tolist(),
                   base_hit=bool(wins[0,i]),augmentation_hit=bool(wins[4,i]),
                   flags=flags[0,2*i:2*i+2].tolist()) for i,r in enumerate(roster)
              if not (wins[4,i] and wins[0,i])]
    same(len(failed)+result["center"]["other"]["sets"]["all"]["change"]["both"],78)
    result["check"] = dict(archived_scores=int(raw.size),max_gap_mm=gap,
                          camera_count=int(expected.size),camera_gap_mm=float(abs(expected-a['scores']).max()),
                          automatic_scores=int(z.size),max_device_gap_mm=float(abs(z-a["raw"]).max()))
    out.mkdir()
    dump(out/"failures.json",failed)
    dump(out/"results.json",result)
    dump(out/"matches.json",matches)
    np.savez(out/"evaluation.npz",ids=ids,rid=rid,uv=uv,raw=raw,target=target,
             flags=flags,y=y,z=routed,**gold)
    print(result["primary"])
    print(result["check"])
    for key in ("center","largest"):
        d = result[key]
        for group in ("same","other"):
            g = d[group]["sets"]
            print(key,group,[[v["methods"][m]["both"] for m in ("base","derivative","smooth","shift","augment")]
                             for v in [g[k] for k in ("all","reverse","same","other")]],g["all"]["change"])
        print(key,d["three"]["all"],d["assignment"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("stream","old","prior","tangent","run","pin","out"):
        parser.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(parser.parse_args()))
