"""Train one shared residual router on three frozen SFT views and audit by source fold.

Run with a fresh NAS output directory. An official comparison uses cached scores only
when the fixed train and development criteria pass, after all policies are frozen.
"""
from pathlib import Path
import sys
import numpy as np
import native_disagreement_trial as d

w,t=d.w,d.t
SEEDS=d.SEEDS
HIST=Path("artifacts/runs/native_warm_20261128T035637Z_pengxingchen-91")
TEST=Path("artifacts/runs/native_warm_test_20261128T134824Z_pengxingchen-91")


def targets(items,split):
    g=d.labels(split,{r["id"]:len(r["options"]) for r in items})
    return np.array(["ABCD".index(g[r["id"]]["answer"]) for r in items])


def fit_heads(designs,y,train,full):
    xlist=[]; rewards=[]; refs=[]; heads={}
    for s,(x,a) in designs.items():
        reward=(a[train]==y[train,None]).astype(float)
        warm=(np.array(d.load(HIST/f"heads_{s}.json")["warm"]) if full else w.cold.fit(x[train],reward,"CE"))
        z=x[train]@warm+w.cold.PRIOR
        refs.append(z-np.logaddexp.reduce(z,axis=1,keepdims=True))
        xlist.append(x[train]);rewards.append(reward);heads[s]={"warm":warm}
    for m in ("RL","CE"):
        delta=w.cold.fit(np.concatenate(xlist),np.concatenate(rewards),m,np.concatenate(refs))
        for h in heads.values():
            h[m]=h["warm"]+delta
    return heads


def answer(x,a,h):
    return {"parent":a[:,0],**{m:w.answers(x,a,v) for m,v in h.items()}}


def stats(pred,y):
    result={}
    for s,p in pred.items():
        rl=p["RL"]
        result[s]={k:int(np.sum(v==y)) for k,v in p.items()}
        for k in ("warm","CE","parent"):
            result[s]["vs_"+k]=[int(np.sum((rl==y)&(p[k]!=y))),int(np.sum((rl!=y)&(p[k]==y)))]
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),seeds=SEEDS,design="shared residual across SFT seeds; separate warm intercepts; matched pooled CE; five source folds",gate="positive pooled OOF RL-warm and RL-parent; dev RL above warm and parent in each seed, and pooled RL above CE"))
    base=Path(d.load(t.J/"resources.json")["run"])
    items=t.j.public_rows(t.j.OLD,"train");y=targets(items,"train")
    designs={s:w.design(items,d.load(base/str(s)/"train_features.json")) for s in SEEDS}
    pred={s:{m:np.full(len(y),-1) for m in ("parent","warm","CE","RL")} for s in SEEDS}
    seen=np.zeros(len(y),int)
    groups=np.array([r["source_group"] for r in items])
    for tr,te in w.group_folds(groups.tolist(),20260920):
        d.check(not (set(groups[tr]) & set(groups[te])),"Source overlap")
        seen[te]+=1
        heads=fit_heads(designs,y,tr,False)
        for s,(x,a) in designs.items():
            for k,v in answer(x[te],a[te],heads[s]).items(): pred[s][k][te]=v
    d.check(np.all(seen==1),"Fold coverage")
    for s in SEEDS:
        d.check(pred[s]["warm"].tolist()==d.load(HIST/f"train_{s}.json")["warm"],"Baseline replay")
    train_stats=stats(pred,y);d.immutable(out/"train.json",train_stats)
    heads=fit_heads(designs,y,np.arange(len(y)),True)
    for s in SEEDS:d.immutable(out/f"heads_{s}.json",{k:v.tolist() for k,v in heads[s].items()})
    dev=t.j.public_rows(t.j.OLD,"dev")
    ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",dev,"dev",d.load(base/"study_freeze.json")["assets"]["development_public_sha256"])
    pp={}
    for s in SEEDS:
        x,a=w.design(dev,d.rows_for(dev,t.j.score_rows(t.j.OLD,"dev",dev,s),ev,s))
        pp[s]=answer(x,a,heads[s])
    dev_stats=stats(pp,targets(dev,"dev"));d.immutable(out/"dev.json",dev_stats)
    passed=all(sum(r["RL"]-r[k] for r in train_stats.values())>0 for k in ("warm","parent")) and all(r["RL"]>max(r["warm"],r["parent"]) for r in dev_stats.values()) and sum(r["RL"]-r["CE"] for r in dev_stats.values())>0
    d.immutable(out/"decision.json",dict(test=passed))
    if not passed:return
    items=d.load(TEST/"items.json")
    ev=t.j.joint.evidence_map(TEST/"evidence.json",items,"dev",d.sha(TEST/"evidence.json"))
    for s in SEEDS:
        x,a=w.design(items,d.rows_for(items,d.official_scores(TEST,items,s),ev,s))
        prev=d.load(TEST/f"pred_{s}.json")["rows"]
        p=answer(x,a,heads[s])
        d.check(all(row["id"]==i["id"] and row["parent"]==v for row,i,v in zip(prev,items,p["parent"],strict=True)),"Official replay")
        d.immutable(out/f"pred_{s}.json",dict(rows=[dict(row,**{k:int(v[i]) for k,v in p.items()}) for i,row in enumerate(prev)]))
    d.immutable(out/"blind.json",{str(s):d.sha(out/f"pred_{s}.json") for s in SEEDS})
    d.grade_saved(out,TEST)


if __name__=="__main__":
    run(Path(sys.argv[1]))
