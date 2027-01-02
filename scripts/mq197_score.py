"""Compare paired camera order after the independent CPU check.

python -B scripts/mq197_score.py MQ180 MQ194_FIT FIT FIT_PIN CHECK CHECK_PIN NEW_DIR
Scores sealed single-camera outputs. Publish aggregate tables only.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from mq180_stats import selections, SEED, REPS
from mq180_data import same, require, sign, digest, dump
from mq197_check import checked_inputs
from mq193_fit import sources, BASE, seal
from mq193_score import events, contrast, encode
from mq197_fit import METHODS, code as fitted

from mq194_score import components
from mq194_check import solution

SHAPE = "bfcfa2459a2095749c32b0f53a0ec6ed7d518892debe47ee824fa289fcc599dd"
ORDER = METHODS+("G",)
COMPARE = tuple(("V",k) for k in ORDER if k!="V")+tuple((k,"C") for k in ORDER[2:])
HISTORY = Path(__file__).resolve().parents[1]/"reports/mq180_frames/results.json"


def code():
    return fitted()+[BASE,SHAPE,digest(HISTORY)]+sources("180_check","180_stats","193_check","193_score","194_fit","194_check","194_score","197_check","197_score")


def read(old,folder,pin,shape):
    d,a,c,f,z = checked_inputs(old,folder,pin)
    prior = solution(shape,SHAPE)
    raw = np.concatenate((-f["pred"][...,2],prior["pred"][:,:,1:2]),axis=-1)
    same(sign(raw[:,:,0]),sign(prior["pred"][:,:,0]))
    return d,a,c,f,z,raw


def rms(x):
    return float(np.sqrt((x*x).sum(-1).mean()))


def diagnostic(d,z,f,c,raw):
    """Distinguish low dispersion from accurate reconstructions and sign changes."""
    y = d["targets"]
    b = sign(c["pred"][:,:,2,1])
    truth = sign(y)
    ref = sign(raw[:,:,0])
    strong = (abs(y)>=100).all(2)
    same_sign = truth[:,:,0]==truth[:,:,1]
    result = dict(methods={},true_length_rms=rms(z["y"]),errors={},switches={})
    for j,name in enumerate(METHODS):
        vec = f["pred"][:,:,j]
        world = np.einsum("tvi,tvij->tvj",vec,z["back"][d["subject"]])
        result["methods"][name] = dict(vector_rmse=rms(vec-z["y"]),length_rms=rms(vec),
                    spread_rms=rms(world-world.mean(axis=1,keepdims=True)),
                    depth_rmse=float(np.sqrt(((raw[:,:,j]-y[:,:,0])**2).mean())))
    for scope,mask in (("all",np.ones_like(strong)),("strong_same",strong&same_sign),
                       ("strong_opposite",strong&~same_sign)):
        s = result["errors"][scope] = {}
        for j,name in enumerate(ORDER):
            ct = sign(raw[:,:,j])==truth[:,:,0]
            bt = b==truth[:,:,1]
            cells = np.bincount((2*(~ct)+(~bt).astype(int))[mask],minlength=4)
            s[name] = dict(n=int(mask.sum()),both=int(cells[0]),body_wrong_only=int(cells[1]),
                           camera_wrong_only=int(cells[2]),neither=int(cells[3]))
        test = sign(raw[:,:,1])
        levels = np.digitize(abs(raw[:,:,0]),[25.,100.])
        bins = []
        for i in range(3):
            m = mask&(levels==i)
            flip = m&(ref!=test)
            fixed = flip&(test==truth[:,:,0])
            harm = flip&(ref==truth[:,:,0])
            bins.append(dict(n=int(m.sum()),changes=int(flip.sum()),fixed=int(fixed.sum()),harmed=int(harm.sum())))
        result["switches"][scope] = bins
    return result


def group(y,p,ids,clip,targets,raw):
    require(p.shape==(len(y),2,len(ORDER)) and len(ids)==len(y)==len(clip),"group")
    records = {}
    cnt = {}
    subjects = np.unique(ids)
    for j,k in enumerate(ORDER):
        count,rec = events(y,p[:,:,j])
        rec["macro_pct"] = float(np.mean([100*(count[ids==i]==2).mean() for i in subjects]))
        rec.update(components(targets,raw[:,:,j]))
        same(rec["relation_match"],rec["both"]+rec["match_both_wrong"])
        cnt[k] = count
        records[k] = rec
    changes = {f"{n}-{o}":contrast(cnt[o],cnt[n],ids) for n,o in COMPARE}
    by = []
    for i in subjects:
        sub = ids==i
        fixed = ((cnt["V"]==2)&(cnt["C"]!=2)&sub).sum()
        loss = ((cnt["C"]==2)&(cnt["V"]!=2)&sub).sum()
        by.append([int(i),int(sub.sum()),*[int((cnt[k][sub]==2).sum()) for k in ORDER],
                   int(fixed),int(loss)])
    return dict(n=len(y),clips=len(np.unique(clip)),subjects=by,methods=records,changes=changes)


def score(old,shape,folder,pin,check,checkpin,out):
    require(digest(check)==checkpin and json.loads(check.read_bytes())["parent"]==pin,"check")
    d,aux,c,f,z,raw = read(old,folder,pin,shape)
    y = sign(d["targets"][:,:,0])
    p = sign(raw)
    same(p[:,:,0],sign(c["pred"][:,:,1,0]))
    p[~d["good"]] = 0
    hist = json.loads(HISTORY.read_bytes())["scopes"]
    groups = {}
    for k,pair,m in selections(d,aux):
        row = group(y[m][:,pair],p[m][:,pair],d["subject"][m],aux["clip"][m],
                    d["targets"][m][:,pair,0],raw[m][:,pair])
        prev = hist[k]["methods"]["Q"]
        rec = row["methods"]["C"]
        same([row["n"],rec["both"],rec["both_wrong"]],[hist[k]["n"],prev["both"][0],prev["both_wrong"][0]])
        same(rec["endpoints"],[v[0] for v in prev["endpoint"]])
        groups[k] = row
        r = row["changes"]["V-C"]
        print(k,row["n"],"C V D T G",*[row["methods"][i]["both"] for i in ORDER],
              "V-C pp",round(r["macro_pp"],4),"V-T pp",round(row["changes"]["V-T"]["macro_pp"],4))
    same([groups[k]["n"] for k in ("LR_reverse","LR_same","sparse_reverse","sparse_same","all")],
         [17647,20125,377,461,81097])
    for k in ORDER:
        same(groups["strong"]["methods"][k]["both"],
             sum(groups["LR_"+i]["methods"][k]["both"] for i in ("reverse","same")))
    result = dict(order=ORDER,primary="LR_reverse",comparison="V-C",metric="macro_pp",
                  people_columns=["subject","times",*ORDER,"V_fixed_C","V_harmed_C"],
                  seed=SEED,bootstrap=REPS,groups=groups)
    out.mkdir()
    np.savez_compressed(out/"decisions.npz",pred=p.astype(np.int8))
    encode(out/"results.json",result)
    dump(out/"diagnostic.json",diagnostic(d,z,f,c,raw))
    dump(out/"inputs.json",dict(check=checkpin))
    seal(out,code(),pin)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("old","shape","folder","pin","check","checkpin","out"):
        parser.add_argument(k,type=str if k in ("pin","checkpin") else Path)
    score(**vars(parser.parse_args()))
