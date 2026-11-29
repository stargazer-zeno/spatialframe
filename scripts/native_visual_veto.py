"""Check a fixed visual vote veto against frozen out-of-fold and development predictions.

Run with a new NAS output directory. Compare RL and continued supervision to their
own common warm start. Use only available views; ties preserve the starting answer.
"""
from pathlib import Path
import sys
import numpy as np
import native_shared_residual as shared

d,t,w=shared.d,shared.t,shared.w


def veto(row,baseline,proposal):
    column=20 if row["available"] else 18
    support=np.asarray(row["features"])[:,column]
    return proposal if support[proposal]>support[baseline] else baseline


def evaluate(items,rows,table,y):
    d.check([i["id"] for i in items]==[r["id"] for r in rows],"Item order")
    d.check([r["agent"] for r in rows]==table["parent"],"Parent replay")
    warm=np.array(table["warm"])
    counts={}
    for arm in ("RL","CE"):
        proposal=np.array(table[arm])
        out=np.array([veto(r,a,b) for r,a,b in zip(rows,warm,proposal,strict=True)])
        counts[arm]=dict(correct=int(sum(out==y)),fixed=int(sum((out==y)&(warm!=y))),
            harmed=int(sum((out!=y)&(warm==y))),blocked_fixed=int(sum((proposal==y)&(out!=y))),
            blocked_harmed=int(sum((proposal!=y)&(out==y))))
    counts["warm"]=int(sum(warm==y))
    return counts


def run(out):
    out.mkdir(exist_ok=False,parents=True)
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),policy="strictly higher option-order vote fraction for proposed answer on marked view if available else raw; apply same rule to RL and CE",
        promotion="positive pooled RL-warm on source-held training and development, positive in all development seeds; otherwise no test"))
    parent=Path(d.load(t.J/"resources.json")["run"])
    results={}
    for split in ("train","dev"):
        items=t.j.public_rows(t.j.OLD,split)
        y=shared.targets(items,split)
        if split=="dev":
            ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",items,"dev",d.load(parent/"study_freeze.json")["assets"]["development_public_sha256"])
        results[split]={}
        for s in shared.SEEDS:
            if split=="train":
                path=parent/str(s)/"train_features.json"
                d.check(d.sha(path)==d.load(path.parent/"chain_freeze.json")["train_features"],"Train feature identity")
                rows=d.load(path)
            else:
                rows=d.rows_for(items,t.j.score_rows(t.j.OLD,split,items,s),ev,s)
            table=d.load(shared.HIST/f"{split}_{s}.json")
            results[split][s]=evaluate(items,rows,table,y)
    d.immutable(out/"counts.json",results)
    gains={k:[v["RL"]["correct"]-v["warm"] for v in r.values()] for k,r in results.items()}
    d.immutable(out/"decision.json",dict(gains=gains,promote=sum(gains["train"])>0 and min(gains["dev"])>0))


if __name__=="__main__":
    run(Path(sys.argv[1]))
