"""Open reference data only after checking the MQ206 fit and its CPU replay.

python -B scripts/mq206_score.py MQ180 MQ205 BLIND PIN OUT
Attach camera assignment, projection controls and evaluation-only subgroups.
"""
from pathlib import Path
import sys
import numpy as np
from mq188_media import json_at
from mq205_score import code as historical,groups,records
from mq206_check import verify,predict,check,trained
from mq206_fit import (sources,receipt,dump,sign,table,same,require,prepare,seal,CROSS)
from mq206_stats import combine,report

EVAL = "58dc89d3cf754e19dbe25881428ad01181f9b7a011372e444cdb13f84e503603"


def code():
    return trained()+historical()+[EVAL]+sources("206_check","206_stats","206_score")


def reference(cross,d,aux,archive):
    require(receipt(cross/"scored",EVAL,historical())["parent"]==CROSS,"evaluation")
    e = table(cross/"scored/evaluation.npz")
    rid = e["rid"]
    roster = records(cross/"panel")
    same(d["subject"][rid],np.repeat(np.arange(13),10))
    for key in ("clip","frame"):
        same(aux[key][rid],[r[key] for r in roster])
    same(e["target"],d["targets"][rid][:,[0,2]])
    same(e["y"],sign(e["target"][:,:,[1,0]]))
    same(e["y"][:,0,0],e["y"][:,1,0])
    parts = groups(e["target"])
    for key,b in parts.items():
        same(b,e[key])
    x,ok,height,_ = prepare(e["uv"],np.ones((260,8),bool))
    same(ok,True)
    same(height,aux["height"][rid][:,[0,2]].ravel())
    np.testing.assert_allclose(x,d["features"][rid][:,[0,2]].reshape(260,16),atol=1e-11,rtol=0)
    prior = archive["pred"][rid][:,[0,2],2,:]
    check(prior,e["raw"][:,:,:2])
    return e,x,height,prior,parts


def score(old,cross,path,pin,out):
    f,a,d,aux,archive,audit = verify(old,cross,path,pin)
    e,x,height,prior,parts = reference(cross,d,aux,archive)
    projected = predict(f,x,f["who"])
    audit["projection_gap_mm"] = check(projected[2],prior[:,:,0].ravel())
    _,valid,h,_ = prepare(a["uv"],a["joint_ok"])
    heights = np.vstack((np.where(valid,h,0),height))
    axes = np.concatenate((f["pred"],sign(projected)[:,None,:]),axis=1)
    body = np.vstack((f["body"],sign(prior[:,:,1]).ravel())).reshape(3,130,2)
    z = combine(axes,heights)
    y = e["y"]
    r = report(z,body,y,e["flags"],parts)
    previous = json_at(cross/"scored/results.json")
    for key in ("center","largest"):
        for subset in ("all","reverse","same","other","aligned","conflict","uncertain"):
            u = previous[key]["sets"][subset]["methods"]["matched"]
            v = r[key]["sets"][subset]["methods"]["original"]
            same([v["left"],v["right"],v["both"],v["four"]],
                 [*u["camera"]["left_right"],u["camera"]["correct"],u["all_four"]])
    r["checks"] = audit
    out.mkdir()
    dump(out/"results.json",r)
    np.savez(out/"evaluation.npz",z=z,y=y,body=body,flags=e["flags"],projected=projected,
             heights=heights,rid=e["rid"],**parts)
    print(r["primary"])
    print(audit)
    for key in ("center","largest","projection"):
        q = r[key]["sets"]["all"]
        print(key,[m["both"] for m in q["methods"].values()],q["change"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    old,cross,path,pin,out = sys.argv[1:]
    score(Path(old),Path(cross),Path(path),pin,Path(out))
