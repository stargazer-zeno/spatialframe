"""Independently audit one completed language-LoRA pair. Invoke with the NAS run path.

Verify actual optimizer exposures, positive gradient activity, checkpoint bindings,
distinct weights, complete development identities and paired answer counts.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import native_language_update as smoke
from report_semantic_gain import _bootstrap
import numpy as np

d,t,shared=smoke.d,smoke.t,smoke.shared


def audit(run):
    cfg=d.load(run/"protocol.json")
    order=cfg["order"]
    d.check(sorted(order)==list(range(2247)) and cfg["updates"]==281 and cfg["batch"]==8,"Invalid study exposure")
    items=t.j.public_rows(t.j.OLD,"dev")
    y=shared.targets(items,"dev")
    ref=d.load(run/"reference.json")
    d.check(all(len(ref[k])==n for k,n in (("train",2247),("dev",556))),"Incomplete frozen reference")
    saved=d.load(run/"metrics.json")["arms"]
    release=t.J
    seed=str(cfg["seed"])
    raw=gzip.decompress((release/seed/"dev_predictions.json.gz").read_bytes())
    d.check(hashlib.sha256(raw).hexdigest()==d.load(release/"blind_freeze.json")["predictions"][seed],"Historical prediction hash")
    upstream=json.loads(raw)
    d.check([r["id"] for r in upstream]==[i["id"] for i in items],"Historical question order")
    answers={};hashes=[]; agent_ref=np.array([r["agent"] for r in upstream])
    for method in ("RL","CE"):
        root=run/method
        lines=[json.loads(x) for x in (root/"updates.jsonl").read_text().splitlines()]
        d.check(len(lines)==cfg["updates"],"Incomplete update log")
        for j,line in enumerate(lines):
            lr=cfg["peak_lr"]*min((j+1)/cfg["warmup"],(len(lines)-j)/(len(lines)-cfg["warmup"]))
            d.check(line["step"]==j+1 and line["items"]==order[j*8:j*8+8] and line["lr"]==lr and
                    all(math.isfinite(line[k]) for k in ("lr","norm","loss")),"Training trace mismatch")
        d.check(any(v["norm"]>0 for v in lines),"No task gradient")
        receipt=d.load(root/"freeze.json");p=root/"dev_predictions.json"
        checkpoint=root/(method.lower()+"_pair")/"adapter_model.safetensors"
        d.check(d.sha(checkpoint)==receipt["adapter"] and d.sha(p)==receipt["predictions"] and receipt["updates"]==281,"Invalid freeze")
        hashes.append(receipt["adapter"])
        rows=d.load(p);d.check([r["id"] for r in rows]==[i["id"] for i in items],"Dev IDs")
        d.check(all(0<=r["answer"]<len(i["options"]) for r,i in zip(rows,items,strict=True)),"Option bounds")
        agent=np.array([r["agent"] for r in rows]);ans=np.array([r["answer"] for r in rows])
        d.check(np.array_equal(agent_ref,agent) and all(r["single"]==u["single"] for r,u in zip(rows,upstream,strict=True)),"Historical baseline mismatch")
        base=agent==y;ok=ans==y
        counts=dict(n=len(y),agent=int(sum(base)),correct=int(sum(ok)),fixed=int(sum(ok&~base)),harmed=int(sum(base&~ok)))
        d.check(saved[method]==counts,"Mismatch with independent recount")
        answers[method]=ok.astype(int)
    d.check(len(set(hashes))==2,"Identical trained checkpoints")
    delta={"RL-Agent":answers["RL"]-(agent_ref==y).astype(int),"RL-CE":answers["RL"]-answers["CE"]}
    domains={}
    for domain in sorted({i["category"] for i in items}):
        mask=np.array([i["category"]==domain for i in items])
        domains[domain]=dict(n=int(mask.sum()),agent=int(sum(agent_ref[mask]==y[mask])),
                             **{arm:int(hits[mask].sum()) for arm,hits in answers.items()})
    return dict(matched_steps=281,training_items=2247,dev=556,arms=saved,domains=domains,paired=_bootstrap(items,delta))


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
