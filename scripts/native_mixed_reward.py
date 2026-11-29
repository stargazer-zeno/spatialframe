"""Train on mixed-correctness path groups and evaluate on all original questions.

Run with a new output directory. RL and CE share the same frozen start, rows,
features and regularization. Gold determines eligibility only during training.
"""
from pathlib import Path
import sys
import numpy as np
import native_shared_residual as shared

d,t,w=shared.d,shared.t,shared.w


def train(x,a,y,warm):
    reward=(a==y[:,None]).astype(float)
    eligible=(reward.min(1)!=reward.max(1))
    xx=x[eligible];rr=reward[eligible]
    z=xx@warm+w.cold.PRIOR
    lp=z-np.logaddexp.reduce(z,axis=1,keepdims=True)
    h={m:warm+w.cold.fit(xx,rr,m,lp) for m in ("RL","CE")}
    return dict(warm=warm,**h),dict(mixed=int(eligible.sum()),recoverable=int(sum(eligible&(a[:,0]!=y))))


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),seeds=shared.SEEDS,fit="all and only training items with mixed correctness across four paths, both methods",official="positive pooled development RL relative to warm and parent; CE disclosed regardless"))
    base=Path(d.load(t.J/"resources.json")["run"])
    items=t.j.public_rows(t.j.OLD,"train");y=shared.targets(items,"train");heads={};oof={};counts={}
    for s in shared.SEEDS:
        source=base/str(s)/"train_features.json"
        d.check(d.sha(source)==d.load(source.parent/"chain_freeze.json")["train_features"],"Feature binding")
        x,a=w.design(items,d.load(source))
        pred={m:np.full(len(y),-1) for m in ("warm","RL","CE","parent")}
        groups=[i["source_group"] for i in items]
        for tr,te in w.group_folds(groups,20260920):
            warm=w.cold.fit(x[tr],(a[tr]==y[tr,None]).astype(float),"CE")
            h,_=train(x[tr],a[tr],y[tr],warm)
            for m,v in shared.answer(x[te],a[te],h).items():pred[m][te]=v
        d.check(pred["warm"].tolist()==d.load(shared.HIST/f"train_{s}.json")["warm"],"Fold replay mismatch")
        oof[s]=pred
        warm=np.array(d.load(shared.HIST/f"heads_{s}.json")["warm"])
        heads[s],counts[s]=train(x,a,y,warm)
        d.immutable(out/f"heads_{s}.json",{m:v.tolist() for m,v in heads[s].items()})
    d.immutable(out/"train.json",dict(eligible=counts,held=shared.stats(oof,y)))
    dev=t.j.public_rows(t.j.OLD,"dev")
    ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",dev,"dev",d.load(base/"study_freeze.json")["assets"]["development_public_sha256"])
    pred={}
    for s in shared.SEEDS:
        x,a=w.design(dev,d.rows_for(dev,t.j.score_rows(t.j.OLD,"dev",dev,s),ev,s))
        pred[s]=shared.answer(x,a,heads[s])
        d.immutable(out/f"dev_{s}.json",{m:v.tolist() for m,v in pred[s].items()})
    y=shared.targets(dev,"dev")
    ds=shared.stats(pred,y)
    for s,p in pred.items():
        for m in ("warm","CE","RL"):
            ds[s][m+"_fixed_harmed"]=[int(sum((p["parent"]!=y)&(p[m]==y))),int(sum((p["parent"]==y)&(p[m]!=y)))]
    d.immutable(out/"dev.json",ds)
    passed=all(sum(r["RL"]-r[m] for r in ds.values())>0 for m in ("warm","parent"))
    d.immutable(out/"decision.json",dict(test=passed))
    if not passed:return
    items=d.load(shared.TEST/"items.json")
    ev=t.j.joint.evidence_map(shared.TEST/"evidence.json",items,"dev",d.sha(shared.TEST/"evidence.json"))
    for s in shared.SEEDS:
        rows=d.rows_for(items,d.official_scores(shared.TEST,items,s),ev,s)
        x,a=w.design(items,rows);p=shared.answer(x,a,heads[s])
        prev=d.load(shared.TEST/f"pred_{s}.json")["rows"]
        d.check(all(r["id"]==q["id"] and r["parent"]==z and r["warm"]==v for r,q,z,v in zip(prev,items,p["parent"],p["warm"],strict=True)),"Endpoint replay")
        d.immutable(out/f"pred_{s}.json",dict(rows=[dict(r,**{m:int(v[i]) for m,v in p.items()}) for i,r in enumerate(prev)]))
    d.immutable(out/"blind.json",{str(s):d.sha(out/f"pred_{s}.json") for s in shared.SEEDS})
    d.grade_saved(out,shared.TEST)


if __name__=="__main__":
    run(Path(sys.argv[1]))
