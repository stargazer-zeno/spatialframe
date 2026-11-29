"""Fit and evaluate two small frozen-router variants. Run from the checkout with OUT and official input run.

Uses only training labels to fit, development labels to choose a shared recipe,
and freezes all official predictions before reading official answers.
"""
import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np

import native_warm_router as w
import test_frozen_warm_router as t
from native_chain_scores import check, load, sha, SEEDS
from eval_native_gain_gate import immutable, labels

METHODS = ("warm", "RL", "CE")
RECIPES = ("sum_votes", "disagreement")


def choose(x, arms, weights, recipe):
    z = x @ weights + w.cold.PRIOR
    if recipe == "disagreement":
        return arms[np.arange(len(x)), z.argmax(axis=1)]
    p = np.exp(z-z.max(axis=1, keepdims=True))
    votes = np.stack([(p*(arms == a)).sum(axis=1) for a in range(4)], axis=1)
    return votes.argmax(axis=1)


def rows_for(items, scores, evidence, seed):
    policy = t.j.old.gate.Policy.from_dict(load(t.j.OLD/str(seed)/"policy.json"))
    qs = [t.j.old.question(i,s) for i,s in zip(items,scores,strict=True)]
    prior = t.j.old.decisions(items,qs,policy)
    return [t.j.joint.enhance(i,p,s,evidence[i["id"]]) for i,p,s in zip(items,prior,scores,strict=True)]


def official_scores(run,items,seed):
    scores=[]
    for item in items:
        key=item["id"]+".json"
        raw=load(run/str(seed)/"raw"/key)["scores"]
        marked=load(run/str(seed)/"marked"/key)["scores"] if item["observation"] else raw
        scores.append([dict(shift=s,original_slot=o,direct=raw[s],marked=marked[s]) for s,o,_ in t.rotations(item["options"])])
    return scores


def run(out,old):
    out.mkdir(parents=True,exist_ok=False)
    immutable(out/"protocol.json",dict(code=sha(__file__),official_prior=sha(old/"blind.json"),seeds=SEEDS,
        recipes=RECIPES,selection="max worst dev RL-warm, then sum RL-warm, sum RL, then listed order",
        scope="single retest of historically exposed official split; no per-test fitting"))
    train=t.j.public_rows(t.j.OLD,"train")
    dev=t.j.public_rows(t.j.OLD,"dev")
    yg=lambda split,items: labels(split,{r["id"]:len(r["options"]) for r in items})
    def targets(items,gold):
        return np.array(["ABCD".index(gold[i["id"]]["answer"]) for i in items])
    y=targets(train,yg("train",train))
    yd=targets(dev,yg("dev",dev))
    parent=Path(load(t.J/"resources.json")["run"])
    ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",dev,"dev",load(parent/"study_freeze.json")["assets"]["development_public_sha256"])
    heads={}
    counts={r:[] for r in RECIPES}
    for seed in SEEDS:
        trpath=parent/str(seed)/"train_features.json"
        check(sha(trpath)==load(trpath.parent/"chain_freeze.json")["train_features"],"Train hash")
        x,arms=w.design(train,load(trpath))
        reward=(arms==y[:,None]).astype(float)
        blob=gzip.decompress((t.K/f"heads_{seed}.json.gz").read_bytes())
        check(t.hashlib.sha256(blob).hexdigest()==load(t.K/"resources.json")["heads"][str(seed)],"Head hash")
        orig={k:np.array(v) for k,v in json.loads(blob).items()}
        active=np.any(arms!=arms[:,:1],axis=1)
        z=x[active]@orig["warm"]+w.cold.PRIOR
        ref=z-np.logaddexp.reduce(z,axis=1,keepdims=True)
        trained={k:orig["warm"]+w.cold.fit(x[active],reward[active],k,ref) for k in ("RL","CE")}
        heads[seed]={"sum_votes":orig,"disagreement":dict(warm=orig["warm"],**trained)}
        dx,da=w.design(dev,rows_for(dev,t.j.score_rows(t.j.OLD,"dev",dev,seed),ev,seed))
        for recipe in RECIPES:
            counts[recipe].append({k:int((choose(dx,da,weights,recipe)==yd).sum()) for k,weights in heads[seed][recipe].items()})
    def rank(recipe):
        rows=counts[recipe]
        gains=[r["RL"]-r["warm"] for r in rows]
        return min(gains),sum(gains),sum(r["RL"] for r in rows)
    best=max(RECIPES,key=rank)
    immutable(out/"selection.json",dict(dev=counts,selected=best))
    for seed in SEEDS:
        immutable(out/f"weights_{seed}.json",{k:v.tolist() for k,v in heads[seed][best].items()})
    items=load(old/"items.json")
    evidence=t.j.joint.evidence_map(old/"evidence.json",items,"dev",sha(old/"evidence.json"))
    for seed in SEEDS:
        x,a=w.design(items,rows_for(items,official_scores(old,items,seed),evidence,seed))
        prev=load(old/f"pred_{seed}.json")["rows"]
        check([r["id"] for r in prev]==[r["id"] for r in items] and np.array_equal(a[:,0],[r["parent"] for r in prev]),"Parent identity")
        pred={k:choose(x,a,np.array(v),best) for k,v in load(out/f"weights_{seed}.json").items()}
        immutable(out/f"pred_{seed}.json",dict(rows=[dict(r,**{k:int(v[i]) for k,v in pred.items()}) for i,r in enumerate(prev)]))
    immutable(out/"blind.json",{str(s):sha(out/f"pred_{s}.json") for s in SEEDS})
    # Reuse the historical evaluator on exactly the same bound questions and gold.
    grade_saved(out,old)


def grade_saved(out,old):
    grade_dir=out/"evaluation"
    grade_dir.mkdir(exist_ok=True)
    for name in ("inputs.json","protocol.json"):
        shutil.copyfile(old/name,grade_dir/name)
    for name in ["blind.json",*(f"pred_{s}.json" for s in SEEDS)]:
        shutil.copyfile(out/name,grade_dir/name)
    t.grade(grade_dir)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("old",type=Path)
    args=parser.parse_args()
    run(args.out,args.old)
