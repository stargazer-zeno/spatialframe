"""Score sealed MQ203 predictions with full-pool position consensus.

python -B scripts/mq203_score.py RUN PIN MQ200 MQ198 NEW_DIR
Inputs for scoring are opened after replaying and verifying the prediction lock.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from mq190_stats import assignment,membership
from mq200_score import code as scored,old_score,EVAL,BLIND
from mq203_lock import (code as locked,inputs,replay,require,same,receipt,table,seal,
                        ACTORS,dump,json_at,HEADS,sources,BASE,LEGACY)
from mq203_stats import summarize

HISTORY = "f128ffa7b8bffe792e295d6e6d9619a19a6fe563036ee093c091830aeda8be5a"


def code():
    return locked()+scored()+[HISTORY]+sources("203_stats","203_score")


def verify(run,pin,before,past):
    require(receipt(run/"blind",pin,locked())["parent"]==ACTORS,"selection lock")
    rows,candidates = inputs(before,past)
    a = table(run/"blind/selected.npz")
    original,trace = replay(rows,candidates)
    require(trace==json_at(run/"blind/trace.json"),"reason")
    for k,t in original.items():
        same(a[k],t)
    require(receipt(before/"scored",HISTORY,scored())["parent"]==ACTORS,"prior archive")
    require(receipt(past/"scored",EVAL,old_score())["parent"]==BLIND,"targets")
    d = table(past/"scored/evaluation.npz")
    # A filtered policy never removes actors from the evaluation proxy.
    pos = [assignment(row,ref) for row,ref in zip(rows,d["uv"],strict=True)]
    f = np.array([[membership(m,int(j)) for m,j in zip(pos,policy,strict=True)]
                  for policy in a["ids"]])
    prior = table(before/"scored/evaluation.npz")
    for k,key in enumerate(BASE):
        same(f[k],prior["flags"][LEGACY.index(key)])
        same((a["pred"][k].reshape(65,2,3)==d["y"]).all(1),
             prior["hits"][LEGACY.index(key)])
    return a,f,d


def score(run,pin,before,past,out):
    a,f,d = verify(run,pin,before,past)
    result,e = summarize(a,f,d["y"],d["ids"])
    old = json_at(before/"scored/results.json")["summary"]["all"]
    for key in BASE:
        for label in HEADS:
            for col in ("views","ends","both","missing","incomplete"):
                same(result["table"][key]["heads"][label][col],old[key][label][col])
    s = result["old_support"]
    same([s["incomplete"],s["common"]],[19,46])
    out.mkdir()
    dump(out/"results.json",result)
    np.savez(out/"evaluation.npz",**e)
    print("primary",result["main"])
    for key,row in result["table"].items():
        print(key,[row["heads"][h]["both"] for h in HEADS],
              row["heads"]["B"]["bound"],row["location"])
    print("coverage",{k:v for k,v in s.items() if not isinstance(v,dict)})
    seal(out,code(),parent=pin)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("run","pin","before","past","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
