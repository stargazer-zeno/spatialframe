"""Compare paired camera order after the independent CPU check.

python -B scripts/mq194_score.py MQ180 FIT FIT_PIN CHECK CHECK_PIN NEW_DIR
Scores sealed single-camera outputs. Publish aggregate tables only.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from mq180_stats import selections, SEED, REPS
from mq180_data import same, require, sign, digest, dump
from mq194_check import checked_inputs
from mq193_fit import sources, BASE, seal
from mq193_score import events, contrast, encode
from mq194_fit import METHODS, code as fitted

ORDER = METHODS
COMPARE = tuple(("G",k) for k in ORDER if k!="G")+tuple((k,"C") for k in ORDER[2:])
HISTORY = Path(__file__).resolve().parents[1]/"reports/mq180_frames/results.json"


def code():
    return fitted()+[BASE,digest(HISTORY)]+sources("180_check","180_stats","193_check","193_score","194_check","194_score")


def components(y,raw):
    """Decompose distance errors into common and differential parts in mm."""
    require(raw.shape==y.shape==(len(y),2) and np.isfinite(raw).all(),"camera pairs")
    e = raw-y
    m = e.mean(1)
    b = (e[:,0]-e[:,1])*.5
    ref = sign(y)
    p = sign(raw)
    reverse = (ref[:,0]!=ref[:,1])
    opposite = p[:,0]*p[:,1]<0
    decisive = (p!=0).all(1)
    matched = decisive&(reverse==opposite)
    good = ((raw[:,0]-raw[:,1])*(y[:,0]-y[:,1]))>0
    suppressed = reverse&decisive&(~opposite)&good
    return dict(common_rmse=float(np.sqrt(np.mean(m*m))),
                difference_rmse=float(np.sqrt(np.mean(b*b))),
                predicted_reverse=int(opposite.sum()),relation_match=int(matched.sum()),
                match_both_wrong=int((matched&(p!=ref).all(1)).sum()),
                suppressed_reverse=int(suppressed.sum()))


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
        fixed = ((cnt["G"]==2)&(cnt["C"]!=2)&sub).sum()
        loss = ((cnt["C"]==2)&(cnt["G"]!=2)&sub).sum()
        by.append([int(i),int(sub.sum()),*[int((cnt[k][sub]==2).sum()) for k in ORDER],
                   int(fixed),int(loss)])
    return dict(n=len(y),clips=len(np.unique(clip)),subjects=by,methods=records,changes=changes)


def score(old,folder,pin,check,checkpin,out):
    require(digest(check)==checkpin and json.loads(check.read_bytes())["parent"]==pin,"check")
    d,aux,c,f = checked_inputs(old,folder,pin)
    y = sign(d["targets"][:,:,0])
    p = sign(f["pred"])
    same(p[:,:,0],sign(c["pred"][:,:,1,0]))
    p[~d["good"]] = 0
    hist = json.loads(HISTORY.read_bytes())["scopes"]
    groups = {}
    for k,pair,m in selections(d,aux):
        row = group(y[m][:,pair],p[m][:,pair],d["subject"][m],aux["clip"][m],
                    d["targets"][m][:,pair,0],f["pred"][m][:,pair])
        prev = hist[k]["methods"]["Q"]
        rec = row["methods"]["C"]
        same([row["n"],rec["both"],rec["both_wrong"]],[hist[k]["n"],prev["both"][0],prev["both_wrong"][0]])
        same(rec["endpoints"],[v[0] for v in prev["endpoint"]])
        groups[k] = row
        r = row["changes"]["G-C"]
        print(k,row["n"],"C G D T S R",*[row["methods"][i]["both"] for i in ORDER],
              "G-C pp",round(r["macro_pp"],4),"G-T pp",round(row["changes"]["G-T"]["macro_pp"],4))
    same([groups[k]["n"] for k in ("LR_reverse","LR_same","sparse_reverse","sparse_same","all")],
         [17647,20125,377,461,81097])
    for k in ORDER:
        same(groups["strong"]["methods"][k]["both"],
             sum(groups["LR_"+i]["methods"][k]["both"] for i in ("reverse","same")))
    result = dict(order=ORDER,primary="LR_reverse",comparison="G-C",metric="macro_pp",
                  people_columns=["subject","times",*ORDER,"G_fixed_C","G_harmed_C"],
                  seed=SEED,bootstrap=REPS,groups=groups)
    out.mkdir()
    np.savez_compressed(out/"decisions.npz",pred=p.astype(np.int8))
    encode(out/"results.json",result)
    dump(out/"inputs.json",dict(check=checkpin))
    seal(out,code(),pin)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("old","folder","pin","check","checkpin","out"):
        parser.add_argument(k,type=str if k in ("pin","checkpin") else Path)
    score(**vars(parser.parse_args()))
