"""Recount MQ185 by reversing the historical anchor and rebuilding group weights.

python -B scripts/mq185_audit.py RUNS RUN BLIND_PIN SCORE_PIN NEW_JSON
Check restored predictions, section metrics, paired changes and uncertainty.
"""
import argparse
from pathlib import Path
import numpy as np
from mq77_inputs import seal, load
from mq176_audit import region
from mq177_audit import check_dist
from mq181_audit import independent
from mq181_stats import SCORES, PRIOR
from mq185_data import TAGS, array, run, receipt, versions, dump, require, same
from mq185_check import METHODS, PAIRS, sources
from mq185_stats import NAMES, code


def changes(stat,h,k):
    diff = h.astype(int)-k.astype(int)
    same((diff==1).sum(0),stat["gain"])
    same((diff==-1).sum(0),stat["loss"])


def section(table,g,t,m):
    same([len(t),len(set(g))],[table["n"],table["groups"]])
    same(m[:,-1].sum(0),table["Full"])
    same(sorted(table["methods"]),sorted(METHODS))
    same(sorted(table["comparisons"]),sorted(x+"-"+y for x,y in PAIRS))
    for j,key in enumerate(METHODS):
        row = table["methods"][key]
        on = np.flatnonzero(t[:,j])
        same([len(on),len(t)-len(on),m[on,j,0].sum()],[row["direct"],row["fallback"],row["direct_hits"]])
        same(m[:,j].sum(0),row["correct"])
        changes(row["vs_full"],m[:,j],m[:,-1])
    for name,row in table["comparisons"].items():
        i,j = [NAMES.index(key) for key in name.split("-")]
        changes(row,m[:,i],m[:,j])
        on = np.flatnonzero(t[:,i]*t[:,j])
        a,b = m[on,i,0],m[on,j,0]
        both = np.sum(a&b)
        same([len(on),sum(a),sum(b),sum(a)-both,sum(b)-both],
             [row[k] for k in ("common","left","right","common_gain","common_loss")])


def audit(root,folder,pin,score,out):
    meta = receipt(folder/"blind",pin,sources())
    receipt(folder/"panel",meta["panel"],versions())
    require(receipt(folder/"scored",score,code())["blind"]==pin,"scored source")
    report = load(folder/"scored/results.json")
    same(report["order"],NAMES)
    hits = array(folder/"scored/hits.npz")
    diffs = load(folder/"blind/recount.json")["panels"]
    check = {}
    for q,tag in enumerate(TAGS):
        parent = run(root,tag)
        require(seal(parent/"scored",SCORES[q])["blind"]==PRIOR[q],"historical source")
        seal(parent/"blind",PRIOR[q])
        u = array(parent/"blind/predictions.npz")
        ix = u["main"] if q else np.arange(67)
        a = array(folder/"blind"/(tag+".npz"))
        same(a["ids"],u["ids"])
        same(a["sha"],u["sha"])
        t = a["tools"]
        hist = (np.load(parent/"scored/hits.npy",allow_pickle=False) if q
                else array(parent/"scored/hits.npz")["hit"])
        ans = np.repeat(u["votes"][:,None],len(NAMES),axis=1)
        for j,k in enumerate(METHODS):
            for r,p in enumerate(ix):
                if t[r,j]:
                    ans[p,j] = t[r,j]
        same(ans[:,:-1],a["answer"])
        actual = independent(u["answer"],hist,ans,ix)
        same(actual,hits[tag])
        panel = report["panels"][tag]
        same(len(actual),panel["n"])
        for j,name in enumerate(NAMES):
            same(actual[:,j].sum(0),panel["all_rows"][name])
        masks = {"eligible":np.ones(len(ix),bool)}
        if q:
            masks["unlinked"] = ~u["shared"][ix]
        for field in ("part","category"):
            v = u[field][ix]
            for val in set(v):
                masks[field+"_"+str(val)] = v==val
        same(sorted(masks),sorted(panel["sections"]))
        same(sorted(panel["paired"]),sorted(diffs[tag]))
        for key,mask in masks.items():
            rows = ix[mask]
            groups = u["group"][rows]
            section(panel["sections"][key],groups,t[mask],actual[rows])
            if key in ("eligible","unlinked"):
                stream = region(groups)
                for x,y in PAIRS:
                    name = x+"-"+y
                    i,j = NAMES.index(x),NAMES.index(y)
                    diff = actual[rows,i,0].astype(int)-actual[rows,j,0]
                    check_dist(diff,groups,panel["paired"][key][name],stream)
                    p = diffs[tag][key][name]
                    changed = ans[rows,i]!=ans[rows,j]
                    same(changed.sum(0),p["changed"])
                    same(len(set(groups[changed[:,0]])),p["changed_groups"])
                    np.testing.assert_allclose(p["maximum_pp"],100*changed.sum(0)/len(rows),atol=1e-12)
                    same(np.count_nonzero(t[mask,i]*t[mask,j]),p["common"])
        check[tag] = dict(historical_cells=int(hist.size),checked_cells=int(actual.size),
                          sections=len(masks),grouped=len(panel["paired"])*len(PAIRS),
                          eligible=len(ix),retained=len(ans)-len(ix))
    require(not out.exists(),"output exists")
    dump(out,check)
    print(check)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,t in (("root",Path),("folder",Path),("pin",str),("score",str),("out",Path)):
        p.add_argument(key,type=t)
    audit(**vars(p.parse_args()))
