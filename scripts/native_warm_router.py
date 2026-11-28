"""Fit one CE-initialized RL router and matched continued supervision; gate dev on source-held training.

Run with a new NAS output directory. Uses the same original options, frozen paths, features and
source groups as native_expert_bandit. Frozen policies and blind predictions precede dev scoring.
"""
from pathlib import Path
import sys

import numpy as np

import native_expert_bandit as cold
import run_native_joint_evidence as joint
from native_chain_scores import SEEDS, check, load, sha
from eval_native_gain_gate import labels, immutable
from mirrorframe.native_gain_gate import group_folds
from report_semantic_gain import _bootstrap

METHODS=("warm","RL","CE")


def design(items,rows):
    check([r["id"] for r in rows]==[i["id"] for i in items],"Misaligned inputs")
    return tuple(map(np.array,zip(*(cold.features(i,r) for i,r in zip(items,rows,strict=True)))))


def heads(x,reward):
    warm=cold.fit(x,reward,"CE")
    z=x@warm+cold.PRIOR
    lp=z-np.logaddexp.reduce(z,axis=1,keepdims=True)
    return {"warm":warm,**{m:warm+cold.fit(x,reward,m,lp) for m in ("RL","CE")}}


def answers(x,arms,w):
    idx=(x@w+cold.PRIOR).argmax(1)
    return arms[np.arange(len(arms)),idx]


def grade(out,split,items,tables):
    gold=labels(split,{r["id"]:len(r["options"]) for r in items})
    y=np.array(["ABCD".index(gold[r["id"]]["answer"]) for r in items])
    deltas={}
    summary={}
    for seed,p in tables.items():
        p={k:np.array(a) for k,a in p.items()}
        summary[seed]={k:int(sum(a==y)) for k,a in p.items()}
        for a,b in (("RL","parent"),("RL","warm"),("RL","CE"),("CE","parent")):
            diff=(p[a]==y).astype(int)-(p[b]==y).astype(int)
            deltas.setdefault(a+"-"+b,[]).append(diff)
            summary[seed][a+"-"+b]=[int(sum(diff==1)),int(sum(diff==-1))]
    paired=_bootstrap(items,{k:np.mean(v,axis=0) for k,v in deltas.items()})
    stable={k:bool(all(d.sum()>0 for d in v) and paired[k]["ci95_pp"][0]>0) for k,v in deltas.items()}
    immutable(out/(split+"_metrics.json"),dict(summary=summary,paired=paired,stable=stable))
    return stable


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    parent=cold.ORIGINAL if hasattr(cold,"ORIGINAL") else Path(load(cold.ROOT/"resources.json")["run"])
    train=joint.public_rows(joint.OLD,"train")
    g=labels("train",{r["id"]:len(r["options"]) for r in train})
    y=np.array(["ABCD".index(g[r["id"]]["answer"]) for r in train])
    immutable(out/"protocol.json",dict(code=sha(__file__),router=sha(cold.__file__),parents=sha(parent/"heads_freeze.json"),
              alpha=cold.L2,kl=cold.KL,design="fixed CE initialization; residual RL or CE toward same reference; strict train check before dev"))
    tables={}
    for seed in SEEDS:
        loc=parent/str(seed)
        check(sha(loc/"train_features.json")==load(loc/"chain_freeze.json")["train_features"],"Parent changed")
        x,arms=design(train,load(loc/"train_features.json"))
        reward=(arms==y[:,None]).astype(float)
        pred={k:np.full(len(y),-1) for k in METHODS}
        for tr,te in group_folds([r["source_group"] for r in train],20260920):
            for k,w in heads(x[tr],reward[tr]).items():
                pred[k][te]=answers(x[te],arms[te],w)
        check(all(np.all(a>=0) for a in pred.values()),"Missing held row")
        pred["parent"]=arms[:,0]
        tables[seed]={k:a.tolist() for k,a in pred.items()}
        immutable(out/f"train_{seed}.json",tables[seed])
        immutable(out/f"heads_{seed}.json",{k:w.tolist() for k,w in heads(x,reward).items()})
    if not grade(out,"train",train,tables)["RL-parent"]:
        return
    dev=joint.public_rows(joint.OLD,"dev")
    ev=joint.joint.evidence_map(joint.DEV_PUBLIC/"public_evidence.json",dev,"dev",load(parent/"study_freeze.json")["assets"]["development_public_sha256"])
    tables={}
    for seed in SEEDS:
        raw=joint.score_rows(joint.OLD,"dev",dev,seed)
        q=[joint.old.question(item,r) for item,r in zip(dev,raw,strict=True)]
        dest=joint.OLD/str(seed)
        policy=joint.old.gate.Policy.from_dict(load(dest/"policy.json"))
        old=joint.old.decisions(dev,q,policy)
        rows=[joint.joint.enhance(i,p,r,ev[i["id"]]) for i,p,r in zip(dev,old,raw,strict=True)]
        x,arms=design(dev,rows)
        saved=load(parent/str(seed)/"dev_predictions.json")
        check([r["agent"] for r in saved]==arms[:,0].tolist(),"Frozen baseline differs")
        heads_saved=load(out/f"heads_{seed}.json")
        tables[seed]={"parent":arms[:,0].tolist(),**{k:answers(x,arms,np.array(w)).tolist() for k,w in heads_saved.items()}}
        immutable(out/f"dev_{seed}.json",tables[seed])
    immutable(out/"blind.json",{str(s):sha(out/f"dev_{s}.json") for s in SEEDS})
    grade(out,"dev",dev,tables)


if __name__=="__main__":
    main(Path(sys.argv[1]))
