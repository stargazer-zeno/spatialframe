"""Freeze MQ82 source supervision, blind transfer observations and separate scoring keys.

python -B scripts/mq82_prepare.py MQ57 MQ58 MQ60 MQ61 MQ74 MQ77 OLD4 OLD8 TRANS4 TRANS8 NEW
Training only. Archive integrity and label linkage are checked here. The fitter receives
only the input subfolder and the transfer policies do not receive scoring keys.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump,digest
from mq61_score import array
from mq77_inputs import (MODELS, SEALS, MAP, TRAIN, VIEWS, capture, seal, load, binary)
from mq77_policy import require, schedules, order, sign

PLAN = "6eeacad13929e8e25b5f9bb677389b33aec2521064140aad6a7aa221fc749da1"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq82_paths/protocol.md"
HICO = "f726cee614a4a37c0607250a8506b4d64686a98b4220dea2bff3fdaac0b877d8"
ARCHIVE = "b0680a625c0eacec8b342312a03d03f94f0b8e7adb570bcf3eab1bf4348a866c"


def file_seal(folder, **kw):
    dump(folder/"seal.json",dict(**kw,files={p.name:digest(p) for p in folder.iterdir()}))


def panel(rows, key, photos):
    z = sorted((r for r in rows if r["panel"] == key),key=lambda r:r["pos"])
    require(len(z) == len(photos) and all(
        j == r["pos"] and r["sha"] == ph["sha"] and r["noun"] == ph["name"]
        for j,(r,ph) in enumerate(zip(z,photos))), "panel")
    require(len({(r["sha"],r["person"]) for r in z}) == len(z), "instance")
    return z


def supplied(source, saved, logits):
    # MQ57 uses positive left-index for candidate 2. Convert to h=+1 for right-at-right.
    a = order(logits[:,4:6])
    l = order(logits[:,2:4])
    np.testing.assert_array_equal(sign(a.mean(1)),saved["action"])
    np.testing.assert_array_equal(sign(l.mean(1)),saved["identity"])
    np.testing.assert_array_equal([2*r["y"]-1 for r in source],saved["y"])
    np.testing.assert_array_equal([2*r["h"]-1 for r in source],saved["left"])
    return dict(a=np.column_stack([sign(a),saved["action"]]),
                h=-np.column_stack([sign(l),saved["identity"]]),
                pose=-saved["pose"], y=saved["y"], ref=-saved["left"], noun=saved["noun"],
                strict=np.array([r["strict"] for r in source]))


def inputs(images, jobs, routes, raw, tokens):
    available = np.array([r["count"]==2 and r["action"] is not None for r in routes])
    use = np.flatnonzero(available)
    require(len(use)==128 and len(images)==len(routes)==242, "all transfers")
    direct_id = np.array([r["direct"] for r in routes])
    act_id, left = np.array([routes[i]["action"] for i in use]).T
    for j,i in enumerate(direct_id):
        require(jobs[i]["i"]==j and jobs[i]["sha"]==images[j]["sha"] and
                not jobs[i]["points"], "direct alignment")
    for j,i in zip(use,act_id):
        pts = jobs[i]["points"]
        require(jobs[i]["i"]==j and jobs[i]["sha"]==images[j]["sha"] and
                pts[0][0]<pts[1][0], "action alignment")
    direct = order(raw[direct_id],choice=True)
    action = order(raw[act_id])
    pose = 1-2*left
    idx = schedules([images[i]["sha"] for i in use])["hash"]
    single = np.array([r["count"]==1 for r in routes])
    fallback = sign(direct.mean(1))
    fallback[single] = [2*r["best"]-1 for r in routes if r["count"]==1]
    require(np.isin(fallback[~available],(-1,1)).all(), "fallback")
    fallback[use] = 0
    rest = (~available)&(~single)
    return dict(a=action,d=direct[use],p=pose,use=use,start=np.column_stack(idx),
                ta=tokens[act_id],td=tokens[direct_id[use]],fallback=fallback,
                extra=np.array([2*rest.sum(),tokens[direct_id[rest]].sum()]))


def targets(rows, records, poses, old, d, obs):
    use, p = obs["use"], obs["p"]
    y = np.array([2*r["y"]-1 for r in rows])
    score = binary([r["pred"]["A"] for r in records])
    direct = binary([r["pred"]["D"] for r in records])
    np.testing.assert_array_equal([2*r["y"]-1 for r in records],y)
    idx = d["block"]==1
    pos = d["row"][idx]
    take = np.searchsorted(use,pos)
    np.testing.assert_array_equal(use[take],pos)
    np.testing.assert_array_equal(obs["a"][take]*p[take,None],old["a"])
    np.testing.assert_array_equal(obs["d"][take],old["direct"])
    np.testing.assert_array_equal(p[take],d["h"][idx])
    for field,values in (("ref",d["ref"][idx]),("y",y[pos]),("located",d["located"][idx])):
        np.testing.assert_array_equal(old[field],values)
    np.testing.assert_array_equal(old["sha"],[rows[i]["sha"] for i in pos])
    require(len(pos)==114 and len(set(pos))==114 and all(
        records[i]["check"]["unique"] and records[i]["check"]["identity"]==(p[j]==ref)
        for i,j,ref in zip(pos,take,old["ref"])), "transfer reference")
    ref, strict = np.zeros(242,int),np.zeros(242,bool)
    ref[pos] = old["ref"]
    strict[pos] = old["located"] & np.array([rows[i]["strict"] for i in pos])
    baseline = obs["fallback"].copy()
    baseline[use] = sign(obs["a"].mean(1))*p
    np.testing.assert_array_equal(baseline,score)
    return dict(y=y,ref=ref,strict=strict,baseline=score,direct=direct,
                counts=np.array([r["count"] for r in poses]),
                noun=np.array([r["noun"] for r in rows]))

def run(first,mid,last,mq61,mq74,mq77,captures,out):
    require(digest(PROTOCOL)==PLAN,"plan")
    source, _, transfer = [seal(x/"score",pin) for x,pin in zip((first,mid,last),SEALS)]
    prior = seal(mq77/"data", ARCHIVE)
    require(digest(mq61/"input/train.npz")==TRAIN==prior["source"], "order archive")
    d = array(mq61/"input/train.npz")
    images, photos = [load(x/"blind/views.json",pin) for x,pin in zip((first,last),VIEWS)]
    rows = load(mq74/"hico/rows.json", HICO)
    a, b = panel(rows,0,images), panel(rows,1,photos)
    require(len({r["sha"] for r in a+b})==354 and
            {r["noun"] for r in a}.isdisjoint({r["noun"] for r in b}),"panel leakage")
    routes = load(last/"pose/map.json",MAP[1])
    jobs = last/"pose/jobs.json"
    size = len(load(jobs))
    records = load(last/"score/records.json")
    out.mkdir()
    inp, key = out/"inputs",out/"keys"
    inp.mkdir()
    key.mkdir()
    for j,k in enumerate(MODELS):
        root = mq77/"data"
        train, hold, original = [array(root/f"{k}_{z}.npz") for z in
                                 ("0_out","1_out","supplied")]
        raw, _, v = capture(captures[j],source["source"][k],k,first/"blind/seal.json",112)
        panel57 = supplied(a,original,raw)
        scores, tokens, rev = capture(captures[j+2],transfer["captures"][k],k,jobs,size)
        require(rev==v==prior["versions"][k],"revision")
        visible = inputs(photos,load(jobs),routes,scores,tokens)
        scoring = targets(b,records[k],routes,hold,d,visible)
        idx = d["block"]==0
        require(idx.sum()==84 and len(set(train["noun"]))==28, "source denominator")
        for field,w in [("pose","h"),("ref","ref"),("y","y"),("sha","sha"),("noun","noun")]:
            np.testing.assert_array_equal(train[field],d[w][idx])
        np.savez(inp/f"{k}_source.npz",a=train["a"]*train["pose"][:,None],p=train["pose"],
                 d=train["direct"],y=train["y"],h=train["ref"],noun=train["noun"],
                 start=np.column_stack(schedules(train["sha"])["hash"]))
        np.savez(inp/f"{k}_transfer.npz",**visible)
        np.savez(key/f"{k}_supplied.npz",**panel57)
        np.savez(key/f"{k}_score.npz",**scoring)
        print(k, len(train["y"]),len(visible["use"]),len(scoring["y"]),scoring["strict"].sum())
    file_seal(inp,plan=PLAN,archive=ARCHIVE,reader=digest(Path(__file__)),versions=prior["versions"])
    file_seal(key,inputs=digest(inp/"seal.json"),hico=HICO)
    print(digest(inp/"seal.json"),digest(key/"seal.json"))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("first","mid","last","mq61","mq74","mq77"):
        cli.add_argument(name,type=Path)
    cli.add_argument("captures",type=Path,nargs=4)
    cli.add_argument("out",type=Path)
    run(**vars(cli.parse_args()))
