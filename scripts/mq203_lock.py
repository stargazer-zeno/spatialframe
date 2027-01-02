"""Run MQ203 on sealed per-candidate measurements without evaluation labels.

python -B scripts/mq203_lock.py MQ200 MQ198 MQ180 MQ197 NEW_DIR
Check the original per-person estimates, seal the remapped policies and coverage.
"""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import monotonic
import numpy as np
from mq180_data import digest,require,same,receipt,prepare,dump
from mq189_measure import points
from mq200_lock import (code as previous,poses,selected,table,params,cpu,decisions,
                        ROUTES as LEGACY,HEADS,json_at,seal,sources)
from mq203_select import select,gather,BASE,ROUTES

PLAN = Path(__file__).resolve().parents[1]/"reports/mq203_visible/protocol.md"
PIN = "e59357b0a3aa7b2941f0d5c96217718cf9a5ea18b3ae3a92a7ea3308c2e65758"
VISUAL = "195576f65d30d64b20b28c9a079464c1f90d8923b8129fe12d42af73e603a2f0"
ACTORS = "e4004f3943947df8736b20290551c82ddfca5a60a24c0f1aba9248229c0c2a3f"


def code():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN,VISUAL,ACTORS]+sources("32_subject","33_routing","203_select","203_lock")


def inputs(before,past):
    require(receipt(before/"blind",ACTORS,previous())["parent"]==VISUAL,"MQ200")
    rows = poses(past)
    ids,trace,logits = selected(rows,before/"capture",VISUAL)
    a = table(before/"blind/pred.npz")
    same(ids,a["ids"])
    same(logits,a["logits"])
    same(a["counts"],[len(row["boxes"])-1 for row in rows])
    require(trace==json_at(before/"blind/choices.json"),"choice trace")
    return rows,a


def verify(rows,a,old,prior):
    coords,good = map(np.stack,zip(*(points(p) for r in rows for p in r["joints"][1:]),strict=True))
    same(a["points"],coords)
    x,valid,_,_ = prepare(coords,good)
    same(a["valid"],valid)
    same(a["who"],np.repeat(np.arange(130)//10,a["counts"]))
    raw = cpu(x,a["who"],params(old,prior))
    np.testing.assert_allclose(raw,a["raw"],atol=1e-6,rtol=1e-10)
    same(decisions(raw,valid),a["pred"])
    return float(abs(raw-a["raw"]).max())


def replay(rows,a):
    ids,trace,counts = [],[],a["counts"]
    eligible = []
    offset = 0
    for row,n in zip(rows,counts,strict=True):
        part = slice(offset,offset+n)
        valid = a["valid"][part]
        picks,reasons = select(row["boxes"],a["logits"][part],valid)
        ids.append(picks)
        trace.append(reasons)
        eligible.append(int(valid.sum()))
        offset += n
    j = np.array(ids).T
    chosen = gather(j,counts,a["pred"])
    valid = gather(j,counts,a["valid"])
    for idx,name in enumerate(BASE):
        k = LEGACY.index(name)
        same(j[idx],a["ids"][:,k])
        same(chosen[idx],a["chosen"][k])
    require(not (valid[3:]^(j[3:]>0)).any(),"selected support")
    return dict(ids=j,valid=valid,pred=chosen,counts=counts,eligible=np.asarray(eligible)),trace


def lock(before,past,old,prior,out):
    v = code()
    t = monotonic()
    rows,a = inputs(before,past)
    gap = verify(rows,a,old,prior)
    check = monotonic()-t
    t = monotonic()
    r,trace = replay(rows,a)
    elapsed = monotonic()-t
    mask = r["eligible"]
    same([len(rows),r["counts"].sum(),mask.sum()],[130,381,330])
    work = dict(routes=ROUTES,heads=HEADS,views=len(rows),candidates=int(r["counts"].sum()),
                eligible=int(mask.sum()),empty=int((mask==0).sum()),single=int((mask==1).sum()),
                multiple=int((mask>1).sum()),usable=r["valid"].sum(1).tolist(),
                abstain_selection=(r["ids"]==0).sum(1).tolist(),
                ties=(np.array(trace)=="tie").sum(0).tolist(),gap_mm=gap,
                check_seconds=check,selection_seconds=elapsed,new_model_calls=0)
    out.mkdir()
    np.savez(out/"selected.npz",**r)
    dump(out/"trace.json",trace)
    dump(out/"config.json",dict(python=sys.version,numpy=np.__version__,pid=os.getpid(),
             cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),dtype="float64",deterministic=True))
    dump(out/"work.json",work)
    print(work)
    seal(out,v,parent=ACTORS)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("before","past","old","prior","out"):
        p.add_argument(name,type=Path)
    lock(**vars(p.parse_args()))
