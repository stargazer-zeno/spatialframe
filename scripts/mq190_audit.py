"""Audit sealed policy choices, coverage proxies, paired gains and local signs.

python -B scripts/mq190_audit.py CAPTURE MEASURE BLIND SCORED PIN NEW_JSON
Use scalar point distances and explicit per-time loops, independently of MQ190 scoring.
"""
import argparse
from pathlib import Path
from math import dist
from collections import Counter

import numpy as np
from mq188_data import PILOT, same, require, array, receipt, write
from mq188_media import json_at
from mq189_measure import JOINTS
from mq190_capture import code as captured
from mq190_measure import code as measured
from mq190_lock import code as locked, NAMES
from mq190_score import code, ROUTES


def extremum(values):
    if not values:
        return None
    top = min(values.values())
    ids = [j for j,v in values.items() if v==top]
    return ids[0] if len(ids)==1 else None


def locate(row,xy):
    x,y = (xy[2]+xy[3])*.5
    covering,areas,central,errors = [],{},{},{}
    for j,(a,b,c,d) in enumerate(row["boxes"][1:],1):
        if a<=x<c and b<=y<d:
            covering.append(j)
        areas[j] = -(d-b)*(c-a)
        central[j] = dist(((a+c)/2,(b+d)/2),(1920,1080))
        pts = [row["joints"][j][k] for k in JOINTS]
        if all(p>=.5 and 0<=u<3840 and 0<=v<2160 for u,v,p in pts):
            errors[j] = sum(dist(p[:2],q) for p,q in zip(pts,xy,strict=True))/8
    ids = (0,extremum(areas),1,extremum(central)) if 0<row["info"]["people"]<=8 else (0,None,None,None)
    require(list(ids)==[row["choices"][k][0] for k in ROUTES],"policy mismatch")
    match = extremum(errors)
    valid = match is not None and covering==[match]
    return [None if not valid or j in (0,None) else j==match for j in ids]


def label(status):
    if False in status:
        return "conflict"
    if None in status:
        return "uncertain"
    return "aligned"


def recount(indices,pred,y):
    hit,off,available = Counter(),Counter(),Counter()
    gain,loss,common,ankle = 0,0,0,0
    for t in indices:
        pair = [2*t,2*t+1]
        both,ok = [],[]
        for k in range(9):
            scores = [pred[j,k]==y[j,k] for j in pair]
            valid = all(pred[j,k]!=0 for j in pair)
            both.append(all(scores))
            ok.append(valid)
            hit[k] += sum(scores)
            off[k] += int(both[-1])
            available[k] += int(valid)
        gain += int(both[2] and not both[0])
        loss += int(both[0] and not both[2])
        common += int(ok[0] and ok[2])
        ankle += int(ok[0] and ok[8])
    row = [len(indices),off[0],off[2],off[3],off[8],gain,loss,common,ankle]
    return row,[[d[k] for k in range(9)] for d in (hit,off,available)]


def audit(capture,measure,blind,scored,pin,path):
    result = receipt(scored,pin,code())
    q = receipt(blind,result["parent"],locked())
    parent = receipt(measure,q["parent"],measured())
    receipt(capture,parent["parent"],captured())
    rows = json_at(capture/"observations.json")
    a = array(measure/"observations.npz")
    z = array(blind/"blind.npz")["pred"]
    s = array(scored/"evaluation.npz")
    y = s["targets"]
    r = json_at(scored/"results.json")
    same(r["methods"],NAMES)
    flags = [locate(row,pt) for row,pt in zip(rows,s["uv"],strict=True)]
    same([len(flags),len(y)],[136,136])
    paired,depth_checks = 0,0
    for k,name in enumerate(ROUTES):
        tags = [label([flags[j][k],flags[j+1][k]]) for j in range(0,136,2)]
        masks = dict(all=range(68),first=range(60),second=range(60,68),
                     reverse=np.flatnonzero(s["reverse"]),same=np.flatnonzero(s["same"]))
        for key,idx in masks.items():
            table = r["counts"][key][name]
            basic,full = recount(idx,z[k,0],y)
            same(full,[table[j] for j in ("single","both","paired")])
            same(basic[5:7],[table["gain"],table["loss"]])
            same(recount(idx,z[k,1],y)[0],r["half"][key][name])
            for tag in ("aligned","conflict","uncertain"):
                sub = [j for j in idx if tags[j]==tag]
                same(recount(sub,z[k,0],y)[0],r["strata"][key][name][tag])
                paired += 1
                if key in r["geometry"]:
                    values = Counter()
                    for t in sub:
                        for i in (2*t,2*t+1):
                            for side in range(2):
                                p,b = a["signs"][k,i,0,:,side]
                                value = p if p==b else 0
                                same(value,a["stable"][k,i,0,side])
                                values["missing" if value==0 else
                                       "correct" if value==s["truth"][i,side] else "wrong"] += 1
                                depth_checks += 1
                    for field in ("correct","wrong","missing"):
                        same(values[field],r["geometry"][key][name][tag][field])
        for clip in PILOT:
            group = r["clips_by_id"][str(clip)][name]
            for tag,counts in group.items():
                idx = [j for j in range(68) if a["clip"][2*j]==clip and (tag=="all" or tag==tags[j])]
                same(recount(idx,z[k,0],y)[0],counts)
                paired += 1
    report = dict(views=len(flags),policy_choices=len(flags)*4,sections=paired,
                  sign_checks_including_pooled=depth_checks,unique_direction_entries=depth_checks//2,
                  reassignment=False,disagreements=0)
    write(path,report)
    print(report)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("capture","measure","blind","scored","pin","path"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    audit(**vars(cli.parse_args()))
