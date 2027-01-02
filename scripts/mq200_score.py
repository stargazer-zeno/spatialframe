"""Score locked actor choices and all candidates using the MQ198 archives.

python -B scripts/mq200_score.py RUN LOCK_PIN MQ198 NEW_OUTPUT
Preserve per-view changes and pair outcomes in a private evaluation archive.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq190_stats import groups, assignment, membership
from mq198_score import code as old_score
from mq200_lock import (code as locked,BLIND,HEADS,ROUTES,LEGACY,same,dump,require,
                        receipt,table,selected,poses,json_at,seal,sources,map_choices)
from mq200_stats import summarize, PRIMARY

EVAL = "2fabddaebfea95f8955f7a0ee415c96256f388e3c78dc83a01df3cdb2ece075b"


def code():
    return locked()+[EVAL]+old_score()+sources("200_stats","200_score")


def load(run,pin,past):
    parent = receipt(run/"blind",pin,locked())["parent"]
    rows = poses(past)
    ids,trace,logits = selected(rows,run/"capture",parent)
    a = table(run/"blind/pred.npz")
    same(ids,a["ids"])
    same(a["logits"],logits)
    same(map_choices(ids,a["counts"]),a["index"])
    same(a["chosen"],a["pred"][a["index"]])
    require(json_at(run/"blind/choices.json")==trace,"choice record")
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"historical scores")
    d = table(past/"scored/evaluation.npz")
    same(a["who"],np.repeat(d["ids"].repeat(2),a["counts"]))
    return rows,trace,a,d


def changes(a,flags,y):
    b = (a["chosen"].reshape(-1,65,2,3)==y).all(2)
    delta = b.astype(int)-b[0]
    switched = a["ids"][:,PRIMARY]!=a["ids"][:,0]
    return dict(hits=b,delta=delta,flags=flags,switched=switched)


def score(run,pin,past,out):
    rows,trace,a,d = load(run,pin,past)
    m = [assignment(r,p) for r,p in zip(rows,d["uv"],strict=True)]
    f = np.asarray([[membership(q,j) for j in choices] for q,choices in zip(m,a["ids"],strict=True)]).T
    for k,key in enumerate(ROUTES[:3]):
        same(f[k],d["flags"][LEGACY.index(key)])
    same([(f[0]==j).sum() for j in (1,-1,0)],[104,24,2])
    multi = a["counts"].reshape(65,2)>1
    masks = dict(all=np.ones(65,bool),**groups(f[0]),both_multi=multi.all(1),
            other_support=~multi.all(1),**{k:d[k] for k in ("reverse","same","other")})
    y = d["y"]
    result = summarize(rows,a,trace,f,y,d["ids"],masks)
    old = json_at(past/"scored/results.json")["counts"]["all"]
    for key in ROUTES[:3]:
        for label in HEADS:
            stats = result["summary"]["all"][key][label]
            require(all(stats[j]==v for j,v in old[key]["heads"][label].items()),"archive counts")
    changeset = changes(a,f,y)
    top = result["summary"]["all"]["contrast"]["B"]
    same(int(changeset["delta"][PRIMARY,:,1].sum()),top["gain"]-top["loss"])
    out.mkdir()
    np.savez(out/"evaluation.npz",**changeset,**masks)
    dump(out/"results.json",result)
    print("main",top)
    for key in (*ROUTES,"uniform"):
        print(key,[result["summary"]["all"][key][k]["both"] for k in HEADS])
    print("actor location",result["selection"]["policy"]["contrast"]["all"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("run","pin","past","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(p.parse_args()))
