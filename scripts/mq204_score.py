"""Verify locked MQ204 predictions, then open the MQ198 reference archive.

python -B scripts/mq204_score.py RUN PIN MQ203 MQ200 MQ198 NEW_DIR
Writes summary and private evaluation arrays for independent recount.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq190_stats import assignment,membership
from mq203_score import code as scored,old_score,EVAL,BLIND
from mq204_lock import (code as locked,bank,replay,require,same,receipt,table,seal,
                        VISIBLE,dump,json_at,HEADS,sources,previous)
from mq204_stats import summarize,evidence

HISTORY = "88bfc3c7275918742cb1599daeded6d48a326fa6a5cfafe46af69cada0003a92"


def code():
    return locked()+scored()+[HISTORY]+sources("204_stats","204_score")


def score(run,pin,visible,before,past,out):
    cap = receipt(run/"blind",pin,locked())["parent"]
    require(receipt(run/"capture",cap,previous())["parent"]==VISIBLE,"capture")
    rows,candidates,old = bank(visible,before,past)
    a = table(run/"blind/selected.npz")
    original,trace,n = replay(run/"capture",rows,candidates,old)
    require(trace==json_at(run/"blind/trace.json"),"reason")
    same(n,json_at(run/"blind/work.json")["pixels_per_condition"])
    for k,t in original.items():
        same(a[k],t)
    require(receipt(visible/"scored",HISTORY,scored())["parent"]==VISIBLE,"prior archive")
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"targets")
    d = table(past/"scored/evaluation.npz")
    pos = [assignment(row,ref) for row,ref in zip(rows,d["uv"],strict=True)]
    f = np.array([[membership(m,int(j)) for m,j in zip(pos,policy,strict=True)]
                  for policy in a["ids"]])
    refs = [0 if m["overflow"] else m["consensus"] or 0 for m in pos]
    analysis = evidence(a,refs)
    print(analysis)
    result,e = summarize(a,f,d["y"],d["ids"])
    result["evidence"] = analysis
    prior = table(visible/"scored/evaluation.npz")
    for key in ("hit","bound","flags"):
        same(e[key][:3],prior[key][[5,3,4]])
    out.mkdir()
    dump(out/"results.json",result)
    np.savez(out/"evaluation.npz",**e,refs=np.array(refs))
    print("primary",result["main"])
    for key,row in result["table"].items():
        print(key,[row["heads"][h]["both"] for h in HEADS],
              row["heads"]["B"]["bound"],row["location"])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("run","pin","visible","before","past","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
