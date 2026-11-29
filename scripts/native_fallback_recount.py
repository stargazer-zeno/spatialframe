"""Score the frozen fallback-only language update on all development questions.

Invoke with a completed paired run. Check the matched training audit, original Agent
and archived view choices, then apply the same route to CE and RL before grading.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from audit_native_language_pair import audit,d,t,shared,_bootstrap


def run(src):
    verified=audit(src)
    seed=str(d.load(src/"protocol.json")["seed"])
    data=gzip.decompress((t.J/seed/"dev_predictions.json.gz").read_bytes())
    d.check(hashlib.sha256(data).hexdigest()==d.load(t.J/"blind_freeze.json")["predictions"][seed],"Visual route identity")
    archived=json.loads(data)
    items=t.j.public_rows(t.j.OLD,"dev")
    d.check([r["id"] for r in archived]==[r["id"] for r in items],"Archive order mismatch")
    available=np.array([r["available"] for r in archived])
    d.check(available.dtype==np.bool_,"Invalid route flags")
    answers={"Agent":np.array([r["agent"] for r in archived])}
    for arm in ("RL","CE"):
        rows=d.load(src/arm/"dev_predictions.json")
        d.check(all(p["id"]==q["id"] and p["agent"]==q["agent"] for p,q in zip(rows,archived,strict=True)),"Row mismatch")
        answers[arm]=np.where(available,answers["Agent"],[r["answer"] for r in rows])
    d.immutable(src/"fallback_predictions.json",{k:v.tolist() for k,v in answers.items()})
    y=shared.targets(items,"dev");hit={m:v==y for m,v in answers.items()}
    delta={f"RL-{k}":hit["RL"].astype(int)-hit[k].astype(int) for k in ("Agent","CE")}
    totals={}
    for k,mask in [("all",np.ones(len(y),bool)),("raw",~available),("marked",available),
                   *[(c,np.array([i["category"]==c for i in items])) for c in ("human","animal")]]:
        totals[k]=dict(n=int(mask.sum()),**{m:int(h[mask].sum()) for m,h in hit.items()})
    d.immutable(src/"fallback_metrics.json",dict(seed=seed,pair_steps=verified["matched_steps"],counts=totals,
        changes={k:[int(sum(v>0)),int(sum(v<0))] for k,v in delta.items()},paired=_bootstrap(items,delta),
        prediction_sha=d.sha(src/"fallback_predictions.json")))


if __name__=="__main__":
    run(Path(sys.argv[1]))
