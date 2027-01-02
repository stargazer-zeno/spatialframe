"""Recount MQ181 from a second historical anchor and paired group weights.

python -B scripts/mq181_audit.py RUNS RUN BLIND_PIN SCORE_PIN NEW_JSON
Check historical decisions, group uncertainty, all reported transitions and costs.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq77_inputs import seal, load
from mq77_policy import require
from mq150_data import run, array, same
from mq176_audit import region
from mq177_audit import check_dist
from mq180_data import receipt
from mq181_data import TAGS, PRIOR, versions
from mq181_check import METHODS, code
from mq181_stats import SCORES, FULL, BOX


def independent(old,hist,answer,ix):
    """Check against the last answered old cell in row-major order."""
    z = np.repeat(hist[:,:1],answer.shape[1],axis=1)
    for row in ix:
        a,k = next((j,t) for j,t in zip(old[row].ravel()[::-1],hist[row].ravel()[::-1]) if j)
        right = a if k else -int(a)
        same(old[row]==right,hist[row])
        z[row] = answer[row]==right
    return z


def check_counts(record,v,h,rows):
    count = int(np.count_nonzero(v))
    same(count,record["direct"])
    same(h.sum(0),record["correct"])
    same(np.count_nonzero(h[:,0]&(v!=0)),record["direct_correct"])
    same(len(v),len(rows))


def audit(root,folder,pin,score,out):
    x = receipt(folder/"blind",pin,code())
    receipt(folder/"panel",x["panel"],versions())
    m = seal(folder/"scored",score)
    require(m["blind"]==pin and m["scored"]==list(SCORES) and
            m["code"]==digest(Path(__file__).with_name("mq181_stats.py")),"score")
    stats = load(folder/"scored/results.json")
    counts = array(folder/"scored/hits.npz")
    result = {}
    for q,tag in enumerate(TAGS):
        old = run(root,tag)
        require(seal(old/"scored",SCORES[q])["blind"]==PRIOR[q],"archive")
        seal(old/"blind",PRIOR[q])
        u = array(old/"blind/predictions.npz")
        hist = (np.load(old/"scored/hits.npy",allow_pickle=False) if q else
                array(old/"scored/hits.npz")["hit"])
        s = stats[tag]
        d,a = [array(folder/k/(tag+".npz")) for k in ("panel","blind")]
        ix = u["main"] if q else np.arange(67)
        for k in ("ids","sha","group","part","category","votes","answer","tools"):
            same(u[k],d[k])
        same(ix,d["main"])
        same(a["ids"],d["ids"])
        same(a["sha"],d["sha"])
        actual = independent(u["answer"],hist,a["answer"],ix)
        same(actual,counts[tag])
        same(s["all_rows"]["n"],len(actual))
        same(s["all_rows"]["Full"],hist[:,0].sum(0))
        for j,key in enumerate(METHODS):
            y = u["votes"].copy()
            active = a["tools"][:,j]!=0
            y[ix[active]] = a["tools"][active,j,None]
            same(y,a["answer"][:,j])
            same(s["all_rows"][key],actual[:,j].sum(0))
        delta = actual[ix,2,0].astype(int)-actual[ix,1,0]
        g = u["group"][ix]
        check_dist(delta,g,s["paired"],region(g))
        names = BOX if q else FULL
        for name,summary in s["sections"].items():
            rows = np.arange(len(ix))
            if name=="unlinked":
                rows = rows[~u["shared"][ix]]
            elif name!="eligible":
                col,value = name.split("_",1)
                rows = rows[u[col][ix]==value]
            take = ix[rows]
            same([len(take),len(set(g[rows]))],[summary["n"],summary["groups"]])
            for j,key in enumerate(names):
                check_counts(summary["legacy"][key],d["tools"][rows,j],hist[take,j],take)
            for j,key in enumerate(METHODS):
                h = actual[take,j]
                entry = summary["methods"][key]
                check_counts(entry,a["tools"][rows,j],h,take)
                for comp,base in (("vs_full",hist[take,0]),("vs_q",actual[take,1]),("vs_b",actual[take,2])):
                    diff = h.astype(int)-base
                    for kind,value in (("gain",1),("loss",-1)):
                        same((diff==value).sum(0),entry[comp][kind])
        row = actual[ix,:,0]
        chosen = row[:,2]
        alt = {}
        for method in ("C","CenterB","AnkleB"):
            j = METHODS.index(method)
            available = a["tools"][:,j]!=0
            alt[method] = dict(common=int(sum(available)),
                b_correct=int(sum(available&chosen)),other_correct=int(sum(available&row[:,j])),
                b_only=int(sum(available&chosen&~row[:,j])),
                other_only=int(sum(available&~chosen&row[:,j])))
        result[tag] = dict(new_cells=int(actual.size),prior_cells=int(hist.size),
            sections=len(s["sections"]),methods=len(METHODS),
            changed=int(sum(a["tools"][:,1]!=a["tools"][:,2])),direct_comparison=alt)
    require(not out.exists(),"new audit path")
    dump(out,result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("pin")
    p.add_argument("score")
    p.add_argument("out",type=Path)
    audit(**vars(p.parse_args()))
