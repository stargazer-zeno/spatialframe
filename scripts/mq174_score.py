"""One MQ174 scoring pass after the 61 original and 18 paired rows are frozen.

python -B scripts/mq174_score.py RUNS BLIND PIN NEW_DIR
Uses only whitelisted training references. Saves counts and private hit masks.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from mq8_data import DATA,digest,dump
from mq30_data import plan,decode
from mq77_inputs import load
from mq77_policy import require
from mq150_data import run,same
from mq170_score import SUMMARY,REPORTS
from mq174_readout import frozen
from mq174_stats import evaluate


def score(root,blind,pin,out):
    x=frozen(blind,pin)
    old=load(REPORTS/"mq167_semantic/summary.json",SUMMARY)
    base=np.array(old["total"]["counts"]["Full"])
    same(base,[483,488,476])
    q,idx,_,_=plan(run(root,"16_body"))
    same([q[i]["sha"] for i in x["ids"]],x["sha"])
    keys=[idx[i]["id"] for i in x["ids"]]
    require(len(set(keys))==len(keys)==61 and len(x["main"])==18,"scope")
    ref=load(DATA/"manifest.json")["outputs"]["train_gold.jsonl"]
    path=DATA/"train_gold.jsonl"
    require(digest(path)==ref,"reference digest")
    with path.open("rb") as stream:
        answers=decode(stream,set(keys))
    y=np.array([answers[k] for k in keys])
    hit=x["answer"]==y[:,None,None]
    same(hit[x["main"],0].sum(0),[14]*3)
    result=evaluate(x,y,base)
    same(result["all61"]["H"]["correct609"],base)
    out.mkdir()
    np.save(out/"hits.npy",hit,allow_pickle=False)
    with (out/"results.json").open("x") as stream:
        json.dump(result,stream,sort_keys=True,separators=(",",":"),allow_nan=False)
        stream.write("\n")
    dump(out/"seal.json",dict(blind=pin,ref=ref,base=SUMMARY,code=digest(Path(__file__)),
         stats=digest(Path(__file__).with_name("mq174_stats.py")),
         files={p.name:digest(p) for p in out.iterdir()}))
    for k,s in result["sections"].items():
        print(k,s["n"],{a:t["correct"] for a,t in s["methods"].items()})
    print("score seal",digest(out/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("blind",type=Path)
    p.add_argument("pin")
    p.add_argument("out",type=Path)
    score(**vars(p.parse_args()))
