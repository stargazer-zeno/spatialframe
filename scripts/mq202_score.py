"""Evaluate MQ202 error detection after verifying the immutable single-view lock.

python -B scripts/mq202_score.py RUN LOCK_PIN MQ201 MQ198 NEW_DIR
Keep individual scores and bootstrap draws in the local run.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq188_media import json_at
from mq201_apply import J,BLIND
from mq201_score import code as previously_scored,old_score,EVAL
from mq202_axes import (VOTES,receipt,table,require,same,sources,ranked,grid,native,controls)
from mq202_lock import code as locked,seal,dump
from mq202_stats import summarize

ARCHIVE = "9c87535b5b6a88e98751dc989eeb9d5d486e2dffc0013f6161a5bb73f14b8858"


def code():
    return locked()+previously_scored()+[ARCHIVE]+sources("202_stats","202_score")


def load(run,pin,latest,past):
    require(receipt(run/"blind",pin,locked())["parent"]==VOTES,"frozen signals")
    a = table(run/"blind/risk.npz")
    g = table(run/"blind/grid.npz")
    d = native(latest)
    for k,v in grid(d).items():
        same(g[k],v)
    for k,v in ranked(d,g,g["z"],controls(latest,d)).items():
        np.testing.assert_array_equal(a[k],v)
    require(receipt(latest/"scored",ARCHIVE,previously_scored())["parent"]==VOTES,"previous")
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"evaluation")
    ev = table(past/"scored/evaluation.npz")
    y = ev["y"][:,:,1]
    same(y[:,0],y[:,1])
    same(a["h"],ev["ids"].repeat(2))
    same((a["pred"].reshape(65,2)==y).all(1),
         table(latest/"scored/evaluation.npz")["hit"][0,:,1])
    return a,y.flatten(),ev["flags"][J]


def score(run,pin,latest,past,out):
    r,y,flags = load(run,pin,latest,past)
    result,e = summarize(r,y,flags)
    prior = json_at(latest/"scored/results.json")["summary"]["all"]["original"]["B"]
    for field in ("both","one","incomplete"):
        same(result["pairs"][field],prior[field])
    same(result["groups"]["all"]["missing"],prior["missing"])
    same(result["groups"]["all"]["answered"]-int(e["error"].sum()),prior["views"])
    out.mkdir()
    dump(out/"results.json",result)
    np.savez(out/"evaluation.npz",**e)
    print(result["pairs"])
    print(result["groups"]["all"])
    for name,row in result["inference"]["methods"].items():
        print(name,row)
    seal(out,code(),parent=pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("run","pin","latest","past","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(p.parse_args()))
