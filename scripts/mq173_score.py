"""Score MQ173 only after the entire decision archive is immutable.

python -B scripts/mq173_score.py RUNS BLIND PIN NEW_DIR
Decode references for the 67 training IDs only. Store aggregate and private checks.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq8_data import DATA,digest,dump
from mq30_data import plan,decode
from mq77_inputs import seal,load
from mq77_policy import require
from mq150_data import run,same
from mq170_lock import frozen_lists
from mq170_score import SUMMARY,REPORTS
from mq173_readout import frozen
from mq173_stats import evaluate

PREV="107522bd7afc277501a4b7b2837e30b4d2a4397098f2608bf32c8c14f904d008"
SCORED="667304136655e682741493f2eb4ca184839388c417b1610ec69e33dcc1e5130a"


def score(root,blind,pin,out):
    x=frozen(blind,pin)
    old=load(REPORTS/"mq167_semantic/summary.json",SUMMARY)
    base=np.array(old["total"]["counts"]["Full"])
    same(base,[483,488,476])
    old_root=run(root,"170_warning")
    prev,_=frozen_lists(old_root/"blind",PREV)
    prior=seal(old_root/"scored",SCORED)
    require(prior["blind"]==PREV and prior["aggregate"]==SUMMARY,"old score")
    order=np.flatnonzero(x["accepted"])
    order=order[x["ids"][order].argsort()]
    for field in ("ids","sha","group","fold","part","direct"):
        same(x[field][order],prev[field])
    same(x["tools"][order,0],prev["vote"])
    q,idx,_,_=plan(run(root,"16_body"))
    same([q[i]["sha"] for i in x["ids"]],x["sha"])
    keys=[idx[i]["id"] for i in x["ids"]]
    require(len(set(keys))==len(keys)==67 and len(order)==64,"training scope")
    path=DATA/"train_gold.jsonl"
    ref=load(DATA/"manifest.json")["outputs"][path.name]
    require(digest(path)==ref==prior["labels"],"reference identity")
    with path.open("rb") as stream:
        labels=decode(stream,set(keys))
    y=np.array([labels[k] for k in keys])
    same(prev["vote"]!=y[order],np.load(old_root/"scored/error.npy",allow_pickle=False))
    require(sum(prev["vote"]==y[order])==51,"old errors")
    result=evaluate(x,y,base)
    same(result["correct609"]["old"],base)
    out.mkdir()
    hit=x["answer"]==y[:,None,None]
    np.savez(out/"hits.npz",hit=hit,direct=x["direct"]==y[:,None],fallback=x["fallback"]==y[:,None])
    with (out/"results.json").open("x") as f:
        json.dump(result,f,sort_keys=True,separators=(",",":"),allow_nan=False)
        f.write("\n")
    dump(out/"seal.json",dict(blind=pin,ref=ref,previous=SCORED,code=digest(Path(__file__)),
         stats=digest(Path(__file__).with_name("mq173_stats.py")),
         files={p.name:digest(p) for p in out.iterdir()}))
    print("correct609",result["correct609"])
    print("score seal",digest(out/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("blind",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    score(**vars(p.parse_args()))
