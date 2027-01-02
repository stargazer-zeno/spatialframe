"""After prediction lock, join the original targets, membership and controls.

python -B scripts/mq191_score.py STREAM MQ190 INPUT BLIND BLIND_PIN OUT
Generate aggregate tables and private evaluation arrays for independent replay.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from mq188_fetch import publish
from mq188_score import code as original
from mq188_media import json_at
from mq189_score import PREVIOUS
from mq190_score import code as previous
from mq190_capture import code as captured
from mq190_measure import code as measured
from mq190_stats import partition, STRATA
from mq191_input import (array, receipt, require, same, code as inputs, SENSORS, LOCK, MEASURE,
                         AUTO, sources, seal)
from mq191_apply import code as locked, validate
from mq191_stats import counts, guide, cohorts

SCORED = "8e689192869f1dfa21bf83fb04730ca7501cba79a71d401cfdc31bae8290deb5"


def code():
    return locked()+[SCORED,PREVIOUS]+sources("191_stats","191_score")


def labels(folder,pin,parent,rows,clip,stable):
    m = receipt(folder,pin,original())
    require(m["parent"]==parent,"score parent")
    s = array(folder/"decisions.npz")
    same(s["rows"],rows)
    same(s["person"],clip//30)
    same(s["stable"],stable)
    y = np.repeat(s["c"].reshape(-1,1),8,axis=1)
    y[:,1] = s["b"].ravel()
    same(abs(y),1)
    same(abs(s["truth"]),1)
    return y,s


def encode(path,obj):
    publish(path,(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode())


def location(prior,a,pred):
    require(receipt(prior/"scored",SCORED,previous())["parent"]==AUTO,"prior score")
    par = receipt(prior/"measure",MEASURE,measured())
    receipt(prior/"capture",par["parent"],captured())
    rows = json_at(prior/"capture/observations.json")
    matches = json_at(prior/"scored/matches.json")
    split = {name:partition(rows,matches,name) for name in SENSORS[1:]}
    shared = np.logical_and.reduce([split[name]["aligned"] for name in SENSORS[2:]])
    m = shared.repeat(2)
    for j in np.flatnonzero(m):
        ids = [rows[j]["choices"][name][0] for name in SENSORS[2:]]
        require(ids[0] is not None and len(set(ids))==1,"shared candidate")
    for k in (3,4):
        for key in ("x","good","raw","stable"):
            same(a[key][2,m],a[key][k,m])
        same(pred[:,2,m,:],pred[:,k,m,:])
    return split,shared


def score(stream,prior,folder,blind,pin,out):
    m = receipt(blind,pin,locked())
    receipt(folder,m["parent"],inputs())
    b = array(blind/"blind.npz")
    a = array(folder/"sensors.npz")
    pred,_,_ = validate(a,b["margin"],array(folder/"anchors.npz"))
    same(pred,b["pred"])
    same(b["ankle"],a["stable"][:,:,:,2])
    y,s = labels(stream/"scored",PREVIOUS,LOCK,a["rows"],a["clip"],a["stable"][0])
    same(a["raw"][0],s["signs"])
    split,shared = location(prior,a,pred)
    old = array(prior/"scored/evaluation.npz")
    same(y,old["targets"][:,:8])
    for k in ("reverse","same","person","truth"):
        same(s[k],old[k])
    same(pred[0,0],old["ref"][:,:8])
    masks = cohorts(s["person"],s["reverse"],s["same"])
    same([int(masks[k].sum()) for k in ("all","reverse","same","other","p0","p1")],[68,13,8,47,60,8])
    results = {}
    previous_stats = json_at(prior/"scored/results.json")
    details = {}
    for k,name in enumerate(SENSORS):
        extra = split.get(name)
        if extra:
            for key in STRATA:
                details[name+"_"+key] = extra[key]
            if k>1:
                extra = {**extra,"shared_box":shared,"aligned_reverse":extra["aligned"]&s["reverse"]}
        r = counts(pred[:,k],y,a["stable"][k],s["truth"],a["clip"],masks,extra)
        for g,p in (("all","all"),("p0","first"),("p1","second"),("reverse","reverse"),("same","same")):
            u = r["groups"][g]
            v = previous_stats["counts"][p][name]
            same([u["C"],u["D"][0]],[v["both"][0],v["both"][2]])
            if k:
                same(u["D"][7],previous_stats["half"][p][name][2])
        results[name] = r
        print(name,r["groups"]["all"]["D"],"nums",r["groups"]["all"]["nums"],
              "reverse",r["groups"]["reverse"]["D"])
    out.mkdir()
    result = dict(guide=guide(),routes=results,shared=int(shared.sum()),
                  shared_reverse=int((shared&s["reverse"]).sum()),shared_identical=True)
    encode(out/"results.json",result)
    np.savez(out/"targets.npz",y=y,truth=s["truth"],person=s["person"],reverse=s["reverse"],
             same=s["same"],shared=shared,**details)
    seal(out,code(),parent=pin)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("stream","prior","folder","blind","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
