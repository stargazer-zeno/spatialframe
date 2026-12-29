"""Recount MQ140 exports, D1 scores, MQ138 costs and paired tests after sealing.

python -B scripts/mq140_audit.py RUN PIN MQ16 MQ138 HAND43 LOWER43 IV_DATA MQ8 RESULT SHA NEW
Only the common training block is graded. Side-only requests are checked without labels.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import read,dump
from mq61_score import array
from mq77_inputs import load,seal
from mq77_policy import require
from mq101_audit import answers
from mq138_audit import coefficient_tail
from mq139_contract import VOTES
from mq140_score import locked,ARMS,MODELS

same=np.testing.assert_array_equal


def inspect(rows,models,x,records):
    same(x["uid"],[r["uid"] for r in rows])
    require(set(records)=={a+"_"+m for a in ARMS for m in models},"submission scope")
    totals={}
    for scope,n in (("original",1),("circular",2)):
        size=0
        for j,arm in enumerate(ARMS):
            for k,m in enumerate(models):
                data=records[arm+"_"+m][scope]
                found={}
                for v in data:
                    key=(v["id"],v["shift"])
                    require(key not in found and v["shift"] in range(n),"duplicated or unexpected row")
                    sign={"A":-1,"B":1,"":0}[v["prediction"]]
                    found[key]=sign if not v["shift"] else -sign
                require(len(found)==n*len(rows),"missing or extra item")
                same([[found[r["key"],s] for s in range(n)] for r in rows],x["answers"][:,j,k,:n])
                size+=len(data)
        totals[scope]=size
    return totals


def raw(rows,side,hand,lower,iv,teacher):
    # Index by recorded order, independently of the prompt-hash lookup.
    def vote(z,s):
        a,b=z[:2]
        return (0 if abs(a-b)<=1e-12 else 1 if b>a else -1)*(-1 if s else 1)
    def bank(folders,index):
        out={}
        for d in folders:
            for t in read(d/"logits.jsonl"):
                if t["view"] in ("choice0","choice1"):
                    k=t[index],int(t["view"][-1])
                    require(k not in out,"repeated raw request")
                    out[k]=vote(t["scores"],k[1])
        return out
    main=[bank([hand/m,lower/m],"i") for m in MODELS[:2]]
    extra=[bank([teacher/m],"id") for m in MODELS[:2]]
    alt={}
    for t in read(iv/"raw.jsonl"):
        require(t["keys"][:2]==["D","D"],"IV direct order")
        for s in (0,1):
            alt[t["i"],s]=vote(t["logits"][s],s)
    main.append(alt)
    def matrix(block,banks,index):
        return np.array([[[d[r[index],s] for s in (0,1)] for d in banks] for r in block])
    return matrix(rows,main,"i"),matrix(side,extra,"key")


def diagnose(direct,y,pred):
    """Post hoc support counts, never used to choose an order or produce answers."""
    a,b=direct.transpose(2,0,1)
    target=y[:,None]
    possible=(a==target)|(b==target)
    wrong=(a==-target)&(b==-target)
    def count(mask):
        return mask.sum(0).tolist()
    out={}
    for k,v in pred.items():
        win=v==target
        out[k]=dict(added=count(win & ~possible),lost=count(~win & possible),
                    from_two_wrong=count(win & wrong),from_miss=count(win & ~possible & ~wrong),
                    net=(win.sum(0)-possible.sum(0)).tolist())
    return dict(either=count(possible),two_wrong=count(wrong),repeat_B=count((a==1)&(b==-1)),
                repeat_A=count((a==-1)&(b==1)),against_either=out)


def main(root,pin,source,history,hand,lower,iv,teacher,result,sha,out):
    report=load(result,sha)
    rows,x,records,groups,ix=locked(root,pin,history)
    side=[r for r in load(root/"inputs/rows.json") if r["block"]=="side"]
    extra=array(root/"blind/side.npz")
    require(len(side)==24 and np.all(extra["routes"]=="native") and not extra["tools"].any()
            and np.all(extra["fees"][...,:2]==1),"side fallback")
    checked=inspect(rows,MODELS,x,records)
    other=inspect(side,MODELS[:2],extra,load(root/"blind/side.json"))
    direct,more=raw(rows,side,hand,lower,iv,teacher)
    same(direct,x["answers"][:,0])
    for j in range(len(ARMS)):
        same(more,extra["answers"][:,j])
    seal(history/"blind",VOTES)
    votes=array(history/"blind/votes.npz")
    costs=array(history/"blind/costs.npz")
    same(votes["ids"][ix],[r["i"] for r in rows])
    pred={"D1":direct[:,:,0]}
    for j,k in enumerate(ARMS[1:],1):
        name="D" if k=="D2" else k
        pred[k]=votes[name][ix]
        bill=costs[name][ix]
        same(bill[:,6:],x["tools"][:,j])
        for s in (0,1):
            same(pred[k],x["answers"][:,j,:,s])
            fee=x["fees"][:,j,:,s]
            same(bill[:,1:4],fee[:,:,2])
            same(bill[:,4],fee[:,2,3])
            for m in range(3):
                same(bill[:,0],fee[:,m,0])
    y,_=answers(source,[r["i"] for r in rows])
    hits={k:v==y[:,None] for k,v in pred.items()}
    for k,v in hits.items():
        same(v.sum(0),report["results"][k]["original"])
    tests=[]
    for k,t in report["comparisons"].items():
        diff=hits[k].astype(int)-hits["D1"]
        same(diff.sum(0),t["net"])
        for i,d in enumerate(diff.T):
            p=coefficient_tail(d,groups)
            require(p==t["p"][i],"paired tail")
            tests.append((p,t["holm"][i]))
    require(len(tests)==6,"multiplicity")
    running=0
    for j,(p,a) in enumerate(sorted(tests)):
        running=max(running,min(1,(len(tests)-j)*p))
        require(running==a,"adjustment")
    stats=diagnose(direct,y,pred)
    checks=dict(common=checked,side=other,direct_cells=direct.size+more.size,
                historical_answers=len(rows)*6*3,historical_ledgers=len(rows)*6,tests=len(tests))
    print(checks,stats)
    dump(out,dict(verified=checks,diagnostic=stats))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","pin","source","history","hand","lower","iv","teacher","result","sha","out"):
        p.add_argument(k,type=str if k in ("sha","pin") else Path)
    main(**vars(p.parse_args()))
