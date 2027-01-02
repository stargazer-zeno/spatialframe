"""Compare paired camera order after the independent CPU check.

python -B scripts/mq193_score.py MQ180 FIT FIT_PIN CHECK CHECK_PIN NEW_DIR
Scores sealed single-camera outputs. Publish aggregate tables only.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from mq180_stats import selections, uncertainty, SEED, REPS
from mq180_data import same, require, sign, digest, dump
from mq193_check import checked_inputs
from mq193_fit import METHODS, code as fitted, sources, BASE, seal

ORDER = ("C",)+METHODS
COMPARE = (("J","I"),("J","T"),("J","C"),("I","C"))
HISTORY = Path(__file__).resolve().parents[1]/"reports/mq180_frames/results.json"


def code():
    return fitted()+[BASE,digest(HISTORY)]+sources("180_check","180_stats","193_check","193_score")


def events(y,p):
    require(p.shape==y.shape==(len(y),2) and (abs(y)==1).all()
            and np.isin(p,[-1,0,1]).all(),"two signed decisions")
    hit = p==y
    count = hit.sum(1)
    histogram = np.bincount(count,minlength=3)
    return count,dict(hist=histogram.tolist(),both=int(histogram[2]),
                      both_wrong=int((p==-y).all(1).sum()),
                      no_answer=int((p==0).any(1).sum()),endpoints=hit.sum(0).tolist(),
                      only_first=int((hit[:,0]&~hit[:,1]).sum()),only_second=int((~hit[:,0]&hit[:,1]).sum()))


def contrast(old,new,ids):
    """Row is number of correct cameras before, column after."""
    trans = np.bincount(old*3+new,minlength=9).reshape(3,3)
    delta = (new==2).astype(int)-(old==2)
    pp = np.asarray([100*delta[ids==i].mean() for i in np.unique(ids)])
    require(len(pp)>0,"no people")
    gain,loss = (int((delta==i).sum()) for i in (1,-1))
    same([gain,loss],[trans[:2,2].sum(),trans[2,:2].sum()])
    u = uncertainty(pp) if len(pp)>1 else None
    return dict(macro_pp=float(pp.mean()),pooled_pp=float(100*delta.mean()),
                fixed=gain,harmed=loss,transitions=trans.tolist(),uncertainty=u,
                wins_ties_losses=[int((pp>0).sum()),int((pp==0).sum()),int((pp<0).sum())])


def group(y,p,ids,clip):
    require(p.shape==(len(y),2,4) and len(ids)==len(y)==len(clip),"group")
    records = {}
    cnt = {}
    subjects = np.unique(ids)
    for j,k in enumerate(ORDER):
        count,rec = events(y,p[:,:,j])
        rec["macro_pct"] = float(np.mean([100*(count[ids==i]==2).mean() for i in subjects]))
        cnt[k] = count
        records[k] = rec
    changes = {f"{n}-{o}":contrast(cnt[o],cnt[n],ids) for n,o in COMPARE}
    by = []
    for i in subjects:
        sub = ids==i
        fixed = ((cnt["J"]==2)&(cnt["I"]!=2)&sub).sum()
        loss = ((cnt["I"]==2)&(cnt["J"]!=2)&sub).sum()
        by.append([int(i),int(sub.sum()),*[int((cnt[k][sub]==2).sum()) for k in ORDER],
                   int(fixed),int(loss)])
    return dict(n=len(y),clips=len(np.unique(clip)),subjects=by,methods=records,changes=changes)


def encode(out,data):
    with out.open("x") as f:
        print(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False),file=f)


def score(old,folder,pin,check,checkpin,out):
    require(digest(check)==checkpin and json.loads(check.read_bytes())["parent"]==pin,"check")
    d,aux,c,f = checked_inputs(old,folder,pin)
    y = sign(d["targets"][:,:,0])
    p = sign(np.concatenate([c["pred"][:,:,1,0:1],f["pred"]],axis=2))
    p[~d["good"]] = 0
    hist = json.loads(HISTORY.read_bytes())["scopes"]
    groups = {}
    for k,pair,m in selections(d,aux):
        row = group(y[m][:,pair],p[m][:,pair],d["subject"][m],aux["clip"][m])
        prev = hist[k]["methods"]["Q"]
        rec = row["methods"]["C"]
        same([row["n"],rec["both"],rec["both_wrong"]],[hist[k]["n"],prev["both"][0],prev["both_wrong"][0]])
        same(rec["endpoints"],[v[0] for v in prev["endpoint"]])
        groups[k] = row
        r = row["changes"]["J-I"]
        print(k,row["n"],"C I J T",*[row["methods"][i]["both"] for i in ORDER],
              "J-I pp",round(r["macro_pp"],4),"J-T pp",round(row["changes"]["J-T"]["macro_pp"],4))
    same([groups[k]["n"] for k in ("LR_reverse","LR_same","sparse_reverse","sparse_same","all")],
         [17647,20125,377,461,81097])
    for k in ORDER:
        same(groups["strong"]["methods"][k]["both"],
             sum(groups["LR_"+i]["methods"][k]["both"] for i in ("reverse","same")))
    result = dict(order=ORDER,primary="LR_reverse",comparison="J-I",metric="macro_pp",
                  people_columns=["subject","times",*ORDER,"J_fixed_I","J_harmed_I"],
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
