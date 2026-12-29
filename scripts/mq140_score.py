"""Grade only the 609 exposed MQ16 training items after MQ140 sealing.

python -B scripts/mq140_score.py RUN PIN MQ16 MQ138 NEW
Primary and circular submissions are stored separately. The 24 extra fallback
items never enter grading.
"""
import argparse
from pathlib import Path
import numpy as np
from annotation.native_official import score
from mq8_data import digest,dump
from mq61_score import array
from mq77_inputs import load,seal
from mq77_policy import require
from mq101_audit import answers,REPS,SEED
from mq133_stats import bounds
from mq138_score import exact,holm
from mq140_inputs import bound,SCHEDULE,MODELS
import mq140_replay as replay
from mq139_native import ARMS

same=np.testing.assert_array_equal


def locked(root,pin,history):
    meta=seal(root/"blind",pin)
    require(meta["code"]==digest(Path(replay.__file__)) and meta["archive"]==digest(Path(replay.archive.__file__))
            and meta["arms"]==list(ARMS) and meta["models"]==list(MODELS),"blind version")
    table=bound(root/"inputs",meta["inputs"])
    rows=[r for r in table if r["block"]=="common"]
    x=array(root/"blind/common.npz")
    same(x["uid"],[r["uid"] for r in rows])
    records=load(root/"blind/common.json")
    same_keys={f"{arm}_{model}" for arm in ARMS for model in MODELS}
    require(set(records)==same_keys and len(rows)==609 and x["answers"].shape==(609,7,3,2)
            and np.isin(x["answers"],[-1,0,1]).all(),"submission shape")
    seal(history/"selected",SCHEDULE)
    original=array(history/"selected/roster.npz")
    ids=[r["i"] for r in rows]
    require(len(set(ids))==609 and set(ids)==set(original["ids"]),"training roster")
    lookup={v:k for k,v in enumerate(original["ids"])}
    ix=np.array([lookup[i] for i in ids])
    for name in ("part","sha"):
        same(original[name][ix],[r[name] for r in rows])
    groups=original["group"][ix]
    require(len(set(groups))==484,"historical grouping")
    return rows,x,records,groups,ix


def metrics(pred,y):
    left,right=y==-1,y==1
    correct=pred==y[:,None,None]
    first,second=correct[:,:,0],correct[:,:,1]
    d0,d1=pred[:,:,0],pred[:,:,1]
    def count(x):
        return x.sum(0).tolist()
    return dict(original=count(first),swapped=count(second),both=count(first & second),
        wrong_both=count(~first & ~second),unanswered=count(d0==0),swap_misses=count(d1==0),
        right=count(d0==1),right_swapped=count(d1==1),
        repeat_letter=count((d0==-d1)&(d0!=0)),stable_side=count((d0==d1)&(d0!=0)),
        macro=(50*(first[left].mean(0)+first[right].mean(0))).round(4).tolist(),
        shared=int((~first.any(1)).sum()),explicit_wrong=int((d0==-y[:,None]).all(1).sum()))


def inference(hit,groups):
    changes={k:hit[k].astype(int)-hit["D1"] for k in ("D2","Full")}
    intervals=bounds(np.stack(list(changes.values()),1),groups)
    raw=np.array([[exact(x,groups) for x in v.T] for v in changes.values()])
    adj=holm(raw.ravel()).reshape(raw.shape)
    return {k:dict(net=d.sum(0).tolist(),pp=(d.mean(0)*100).round(4).tolist(),ci=intervals[i],
                harm=(d<0).sum(0).tolist(),gain=(d>0).sum(0).tolist(),
                p=raw[i].tolist(),holm=adj[i].tolist()) for i,(k,d) in enumerate(changes.items())}


def main(root,pin,source,history,out):
    rows,x,records,groups,_=locked(root,pin,history)
    y,photos=answers(source,[r["i"] for r in rows])
    require(photos=={r["sha"] for r in rows},"train whitelist")
    gold=[dict(id=r["key"],family="human2",n=2,answer="A" if s<0 else "B") for r,s in zip(rows,y,strict=True)]
    results,hits={},{}
    for i,k in enumerate(ARMS):
        pred=x["answers"][:,i]
        panel=metrics(pred,y)
        hits[k]=pred[:,:,0]==y[:,None]
        for j,m in enumerate(MODELS):
            sub=records[k+"_"+m]
            for circular,scope,field in ((False,"original","original"),(True,"circular","both")):
                check=score(gold,sub[scope],circular)
                require(check["total"]==609 and check["correct"]==panel[field][j],"official scorer")
        panel["parts"]={}
        for part in ("hand","foot","leg"):
            mask=np.array([r["part"]==part for r in rows])
            panel["parts"][part]=dict(n=int(mask.sum()),correct=hits[k][mask].sum(0).tolist())
        results[k]=panel
        print(k,panel["original"],panel["swapped"],panel["both"])
    tests=inference(hits,groups)
    report=dict(n=len(rows),groups=len(set(groups)),seed=SEED,reps=REPS,
                right=int((y==1).sum()),results=results,comparisons=tests)
    dump(out,report)
    print(tests)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","pin","source","history","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    main(**vars(p.parse_args()))
