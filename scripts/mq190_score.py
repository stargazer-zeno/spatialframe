"""Evaluate locked predictions by subject, clip, reversal group and location agreement.

python -B scripts/mq190_score.py STREAM PREVIOUS CAPTURE MEASURE BLIND PIN OUT
The post hoc matches never select or replace a prediction.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from mq188_fetch import publish
from mq188_data import array, receipt, read_panel, sources, same, require, write, PILOT
from mq188_media import json_at
from mq188_score import code as previous_score
from mq189_capture import seal, PANEL
from mq189_lock import code as previous_lock
from mq189_score import PREVIOUS
from mq190_capture import code as captured, ROUTES
from mq190_measure import code as measured, SIZES
from mq190_lock import code as locked, NAMES
from mq190_stats import assignment, comparison, compact, person_summary, geometry, partition, STRATA

OLD = "7daba1256555ea90442365dc7ae00ad341808ba0ada28f6c59abf334bd262785"


def code():
    return locked()+[PREVIOUS,OLD]+sources("190_stats","190_score")


def load(stream,previous,capture,measure,blind,pin):
    locked_meta = receipt(blind,pin,locked())
    m = receipt(measure,locked_meta["parent"],measured())
    receipt(capture,m["parent"],captured())
    rows = json_at(capture/"observations.json")
    a = array(measure/"observations.npz")
    b = array(blind/"blind.npz")
    receipt(previous/"blind",OLD,previous_lock())
    old = array(previous/"blind/blind.npz")
    for k,j in enumerate((3,6)):
        same(b["pred"][k,:,-16:],old["pred"][j])
        np.testing.assert_allclose(b["margin"][k,:,-16:],old["margin"][j],atol=1e-8,rtol=0)
    receipt(stream/"scored",PREVIOUS,previous_score())
    data = read_panel(stream/"panel",PANEL)
    t = np.isin(data["clip"],PILOT)
    s = array(stream/"scored/decisions.npz")
    same(a["clip"],np.repeat(PILOT,SIZES))
    same(a["clip"],data["clip"][t].repeat(2))
    same(s["rows"],data["rows"][t])
    same(s["person"],data["subject"][t])
    same([len(s["rows"]),s["reverse"].sum(),s["same"].sum()],[68,13,8])
    y = np.repeat(s["c"].reshape(-1,1),len(NAMES),axis=1)
    y[:,1] = s["b"].ravel()
    ref = s["pred"].reshape(136,-1)
    pred = np.column_stack((ref[:,0],s["body"].ravel(),ref[:,1:8]))
    same(abs(y),1)
    return rows,a,b["pred"],s,data["uv"][t.repeat(2)],y,pred


def sections(s):
    return dict(all=np.ones(68,bool),first=s["person"]==0,second=s["person"]==1,
                reverse=s["reverse"],same=s["same"])


def score(stream,previous,capture,measure,blind,pin,out):
    rows,a,z,s,uv,y,ref = load(stream,previous,capture,measure,blind,pin)
    matches = [assignment(row,point) for row,point in zip(rows,uv,strict=True)]
    masks = sections(s)
    policies = {name:partition(rows,matches,name) for name in ROUTES}
    people,table,by_clip,conditional,depth,half = {},{},{},{},{},{}
    for name,mask in masks.items():
        table[name] = dict(reference=comparison(ref,y,mask))
        conditional[name],depth[name],half[name] = {},{},{}
        for k,policy in enumerate(ROUTES):
            table[name][policy] = comparison(z[k,0],y,mask)
            half[name][policy] = compact(comparison(z[k,1],y,mask))
            split = {}
            for tag,valid in policies[policy].items():
                split[tag] = compact(comparison(z[k,0],y,mask&valid))
            same(sum(np.asarray(split[tag]) for tag in STRATA),compact(table[name][policy]))
            conditional[name][policy] = split
            if name in ("all","first","second"):
                depth[name][policy] = {tag:geometry(a,k,uv,s["stable"][:,0,:2],s["truth"],mask&part)
                    for tag,part in policies[policy].items() if tag in STRATA}
        if name in ("first","second","all"):
            people[name] = {}
            for side in ("all","left","right"):
                m = mask.repeat(2)
                if side!="all":
                    m[int(side=="left")::2] = False
                people[name][side] = person_summary(rows,matches,a,m)
    for i in PILOT:
        t = a["clip"][::2]==i
        by_clip[str(i)] = dict(reference=compact(comparison(ref,y,t)))
        for k,policy in enumerate(ROUTES):
            sub = dict(all=compact(comparison(z[k,0],y,t)))
            for tag in STRATA:
                sub[tag] = compact(comparison(z[k,0],y,t&policies[policy][tag]))
            by_clip[str(i)][policy] = sub
    for name in ("reverse","same"):
        del depth[name]
    result = dict(training=True,subjects=2,clips=len(PILOT),views=len(rows),identity_verified=False,
                  methods=NAMES,routes=ROUTES,parts=["shoulder","hip","knee","ankle"],
                  compact=["times","C","D","R","A","gain","loss","C_D_common","C_A_common"],
                  people=people,counts=table,strata=conditional,clips_by_id=by_clip,
                  half=half,geometry=depth)
    out.mkdir()
    write(out/"matches.json",matches)
    np.savez(out/"evaluation.npz",targets=y,ref=ref,uv=uv,truth=s["truth"],base=s["stable"][:,0,:2],
             reverse=s["reverse"],same=s["same"],person=s["person"])
    text = json.dumps(result,sort_keys=True,allow_nan=False,separators=(",",":"))
    publish(out/"results.json",(text+"\n").encode())
    for label in masks:
        print(label,*(name+"="+str(compact(item)) for name,item in table[label].items()))
    print("aligned",*[conditional["all"][k]["aligned"] for k in ROUTES])
    seal(out,code(),parent=pin)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("stream","previous","capture","measure","blind","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
