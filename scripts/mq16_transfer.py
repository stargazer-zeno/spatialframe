"""Score the predeclared MQ16 single-position transfer and its control.

Run python -B scripts/mq16_transfer.py RUN NEW.json. Each estimate uses
the same directed edges and prompt clusters for both conditions.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, checked
from mq16_fit import load, require, code, verify, REVISIONS
from mq16_patch import ARMS, donors
from mq16_score import Cluster, SEED, DRAWS


def open_patch(run, model, rows):
    root=run/("patch-"+model)
    seal=load(root/"seal.json")
    require(set(seal["files"])=={"config.json","intervention.npz"} and
            all(digest(root/f)==h for f,h in seal["files"].items()),"patch seal")
    cfg=load(root/"config.json")
    require(cfg["model"]==model and cfg["arms"]==list(ARMS) and cfg["seed"]==SEED
            and cfg["code"]==code("patch") and cfg["source"]==digest(run/model/"seal.json"),
            "patch config")
    with np.load(root/"intervention.npz",allow_pickle=False) as data:
        record=dict(data)
    d=donors(rows)
    ii=np.flatnonzero(d>=0)
    require(np.array_equal(record["selected"],ii) and np.array_equal(record["donor"],d[ii])
            and len(ii)==seal["n"]==576 and set(ii)==set(d[ii]),"wrong donor")
    require(record["scores"].shape==(len(ARMS),len(ii),2) and
            all(record[k].shape==(2,len(ii)) for k in ("relative","norm_ratio","energy"))
            and all(np.isfinite(v).all() for v in record.values()) and
            np.all(record["energy"]>0) and record["relative"].max()<.05,
            "invalid interventions")
    return record,seal


def difference(treatment,control,groups):
    if not len(groups):
        return dict(n=0,clusters=0,mean=None,control=None,effect=None,ci=None)
    sampling=Cluster(groups)
    delta=treatment.astype(float)-control
    means=sampling.w@np.bincount(sampling.idx,weights=delta)/sampling.ns
    return dict(n=len(delta),clusters=len(sampling.sizes),mean=float(treatment.mean()),
                control=float(control.mean()),effect=float(delta.mean()),
                ci=np.percentile(means,[2.5,97.5]).tolist())


def analyze(rows, y, old, record):
    ix,donor=record["selected"],record["donor"]
    q=np.array([rows[i]["question"] for i in ix])
    z=record["scores"].astype(float)
    m=z[:,:,1]-z[:,:,0]
    b=m[0]
    ref=old[0,ix,1].astype(float)-old[0,ix,0]
    by_row={r:i for i,r in enumerate(ix)}
    d=b[[by_row[j] for j in donor]]
    diff=(b*d)<0
    opp=y[ix]!=y[donor]
    out=dict(edges=len(ix),templates=len(set(q)),prediction_ties=int((m==0).sum()),
             max_replay_delta=float(np.max(abs(b-ref))),replay_changes=int((np.sign(ref)!=np.sign(b)).sum()),
             max_input_relative_error=float(record["relative"].max()),
             control_norm_range=[float(record["norm_ratio"].min()),float(record["norm_ratio"].max())])
    for k,name in enumerate(("mid","late")):
        real,ctl=m[1+2*k:3+2*k]
        align=difference(real[diff]*d[diff]>0,ctl[diff]*d[diff]>0,q[diff])
        tt=(real-b)*y[donor]
        cc=(ctl-b)*y[donor]
        truth=difference(tt[opp],cc[opp],q[opp])
        toward=difference(tt[opp]>0,cc[opp]>0,q[opp])
        changed=difference(np.sign(real[~opp])!=np.sign(b[~opp]),
                           np.sign(ctl[~opp])!=np.sign(b[~opp]),q[~opp])
        out[name]=dict(follow_prediction=align,margin_toward_label=truth,
                       towards= toward,changed_on_same_label=changed)
    return out


def score(run):
    public=checked(run/"plan","public.jsonl","seal.json")
    patches={m:open_patch(run,m,public) for m in REVISIONS}
    rows,idx,y,folds,archive,meta=verify(run)
    results={}
    for model,(record,seal) in patches.items():
        results[model]=dict(analyze(rows,y,archive[model][1],record),seal=seal)
    def positive(key):
        return all(r["late"][key]["ci"] is not None and r["late"][key]["ci"][0]>0
                   for r in results.values())
    follow=positive("follow_prediction")
    return dict(models=results,seed=SEED,draws=DRAWS,follow=follow,
                label=follow and positive("margin_toward_label"),
                code=code("transfer"),patch=code("patch"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    result=score(args.run)
    dump(args.out,result)
    print(args.out,result["follow"],result["label"])
    for m,v in result["models"].items():
        print(m,v["late"])
