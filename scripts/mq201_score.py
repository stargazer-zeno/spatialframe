"""Evaluate MQ201 after sealing all routes. Retain local errors and hits.

python -B scripts/mq201_score.py RUN LOCK_PIN MQ198 NEW_DIR
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq188_media import json_at
from mq198_score import code as old_score
from mq201_apply import (code as locked,panel,receipt,dump,table,BLIND,HEADS,METHODS,
                         require,same,decisions,seal,sources)
from mq201_stats import summarize

EVAL = "2fabddaebfea95f8955f7a0ee415c96256f388e3c78dc83a01df3cdb2ece075b"


def code():
    return locked()+[EVAL]+old_score()+sources("200_stats","201_stats","201_score")


def load(run,pin,past):
    parent = receipt(run/"blind",pin,locked())["parent"]
    a = table(run/"blind/pred.npz")
    for k,v in panel(run/"capture",parent,past).items():
        same(a[k],v)
    same(a["pred"],decisions(a["values"],a["available"]))
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"historical scores")
    d = table(past/"scored/evaluation.npz")
    same(a["h"][:130],d["ids"].repeat(2))
    return a,d


def score(run,pin,past,out):
    a,d = load(run,pin,past)
    result,e = summarize(a,d)
    previous = json_at(past/"scored/results.json")["counts"]["all"]["largest"]["heads"]
    all_rows = result["summary"]["all"]
    for key in HEADS:
        require(all(all_rows["original"][key][j]==v for j,v in previous[key].items()),"baseline")
    out.mkdir()
    np.savez(out/"evaluation.npz",**e)
    dump(out/"results.json",result)
    print("primary",all_rows["knees"]["B"])
    for key in METHODS:
        print(key,[all_rows[key][h]["both"] for h in HEADS],result["distance"][key]["all"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("run","pin","past","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(p.parse_args()))
