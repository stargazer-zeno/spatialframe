"""Open MQ206 evaluations only after verifying the MQ207 prediction lock.

python -B scripts/mq207_score.py MQ81 MQ172 MQ205 MQ180 MQ206 BLIND PIN OUT
Validate the original readout against MQ206 and write paired results.
"""
from pathlib import Path
import sys
import numpy as np
from mq188_media import json_at
from mq180_data import versions
from mq206_fit import TRAIN,code as base_fit
from mq206_score import code as base_score
from mq207_check import verify,predict,check,trained
from mq207_fit import (sources,receipt,dump,sign,table,same,require,seal,CROSS)
from mq207_stats import combine,report

BLIND = "9bd80becc2257112aa383ac6a5495ecd4a460681450e102031a4714d836e796c"
EVAL = "c107aec191433c4b5c124ddf4b7a6373cf65236dbad64f19d93ba4fabd4495f1"


def code():
    return trained()+base_score()+[BLIND,EVAL]+sources("207_check","207_stats","207_score")


def reference(old,cameras):
    require(receipt(cameras/"blind",BLIND,base_fit())["parent"]==CROSS,"previous blind")
    require(receipt(cameras/"scored",EVAL,base_score())["parent"]==BLIND,"previous score")
    receipt(old/"panel",TRAIN,versions())
    e = table(cameras/"scored/evaluation.npz")
    base = table(cameras/"blind/fitted.npz")
    with np.load(old/"panel/fit.npz",allow_pickle=False) as f:
        ids = e["rid"]
        same(f["subject"][ids],np.repeat(np.arange(13),10))
        same(sign(f["targets"][ids][:,[0,2],:][:,:,[1,0]]),e["y"])
        x = f["features"][ids][:,[0,2]].reshape(260,16)
    return e,base,x


def score(knee,torso,cross,old,cameras,path,pin,out):
    f,audit = verify(knee,torso,cross,path,pin)
    e,base,x = reference(old,cameras)
    audit["base_gap_mm"] = check(f["raw"][0],base["raw"][:2])
    same(f["pred"][0],base["pred"][:2])
    same(f["body"].reshape(2,130,2),e["body"][:2])
    projected = predict(f["params"],x,f["who"])
    audit["projection_gap_mm"] = check(projected[0],e["projected"][:2])
    axes = np.concatenate((f["pred"],sign(projected)[:,:,None,:]),axis=2)
    z = combine(axes)
    same(z[:,:,0],e["z"][:,:2])
    r = report(z,e)
    same(r["center"]["other"]["sets"]["all"]["methods"]["base"]["both"],52)
    r["checks"] = audit
    out.mkdir()
    dump(out/"results.json",r)
    np.savez(out/"evaluation.npz",z=z,projected=projected,**{
        key:e[key] for key in ("y","body","flags","heights","rid","same","other","reverse")})
    print(r["primary"])
    print(audit)
    for key in ("center","largest","projection"):
        for s in ("same","other"):
            q = r[key][s]["sets"]
            print(key,s,[[m["both"] for m in q[k]["methods"].values()]
                         for k in ("all","reverse","same","other")],q["all"]["change"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    *paths,pin,out = sys.argv[1:]
    score(*map(Path,paths),pin,Path(out))
