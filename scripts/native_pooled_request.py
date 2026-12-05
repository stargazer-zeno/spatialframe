"""Learn a pre-tool request override with pooled, source-excluded hierarchical rewards.

Invoke with a new output directory. Uses predicted option semantics and original
view agreement; all reward counts are from train only. Replay dev first; score
official once only if dev RL improves over the unchanged local requester.
"""
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys
import numpy as np

import native_request_epochs as prev
import native_tool_readout_policy as study
from native_semantic_evidence import semantic_axes

base,official=study.base,study.official
load,save,check,sha=study.load,study.save,study.check,study.sha
PARAMS=list(product((3,15,45),(.015,.06,.15)))
ARMS=("RL","CE")


def levels(i,r):
    _,sides,depths=semantic_axes(i["options"])
    d=r["direct"]
    # Only the semantic value of the raw prediction is used, never the slot index.
    fields=(i["category"],r["old_call"],i["part"] or "",(int(sides[d]),int(depths[d])),r["single"]==d)
    return [fields[:k] for k in (2,3,4,5)]


def table(tr):
    totals=defaultdict(lambda:np.zeros(3))
    sources=defaultdict(lambda:np.zeros(3))
    for r in tr:
        # Three upstream models evaluated the same questions. One image-question
        # contributes a total weight of one rather than three to the posterior.
        v=np.array([1.,float(r["g"]>0),float(r["g"]<0)])/3
        for key in r["keys"]:
            totals[key]+=v
            sources[key,r["group"]]+=v
    return totals,sources


def estimate(rows,bank,mass):
    totals,sources=bank
    pp=np.zeros(len(rows));pn=np.zeros(len(rows))
    for idx,r in enumerate(rows):
        pos=neg=0.
        for key in r["keys"]:
            count,p,n=totals.get(key,np.zeros(3))-sources.get((key,r["group"]),np.zeros(3))
            pos=(p+mass*pos)/(count+mass);neg=(n+mass*neg)/(count+mass)
        pp[idx],pn[idx]=pos,neg
    return pp,pn


def switch(p,n,beta,arm):
    # At request-change probability 1/2 the derivative of the Bernoulli KL
    # relative to logit -1 is 1. The RL/CE objectives are convex in probability.
    return (p-n)*(1 if arm=="RL" else 2)>beta


def data(split,seed,items,hashes):
    rows=[]
    if split=="train":
        ck,bank=prev.packet(seed,hashes)
        x=bank["bank"]; g=bank["gains"]
        check(list(bank["groups"])==[i["source_group"] for i in items],"Training order")
        call=prev.start(x,bank["groups"],bank,ck["arms"]["RL"]["best"])>0
        path=base.PARENT/str(seed)/"train_features.json"
        check(sha(path)==load(Path("reports/native_joint_evidence_v1")/str(seed)/"chain_freeze.json")["train_features"],"Train trace")
        raw=load(path)
    else:
        off=split=="official"
        path=(prev.PREVIOUS/f"pred_{seed}.json" if off else official.TRAIN/f"blind_{seed}.json")
        check(sha(path)==(load(prev.PREVIOUS/"seal.json")[str(seed)] if off else hashes[path]),"Sealed request trace")
        raw=load(path)
        src=(official.TEST/f"pred_{seed}.json" if off else base.PARENT/str(seed)/"dev_predictions.json")
        check(sha(src)==(hashes[src] if off else load(Path("reports/native_joint_evidence_v1/blind_freeze.json"))["predictions"][str(seed)]),"Single view binding")
        original=load(src);original=original["rows"] if off else original
    for j,(i,r) in enumerate(zip(items,raw,strict=True)):
        check(i["id"]==r["id"],"Question identity")
        a=dict(id=i["id"],seed=seed,group=i["source_group"],direct=r["direct"])
        if split=="train":
            a.update(single=r["single"],old_call=bool(call[j]),g=int(g[j])*(-1 if call[j] else 1))
        else:
            check(original[j]["id"]==i["id"],"Single order")
            if off:
                a.update(old_call=r["actions"]["RL"],old=r["answers"]["RL"],tool=r["tool_answer"],agent=r["answers"]["Agent"],prior=r["actions"]["Agent"])
            else:
                a.update(old_call=r["RL"]["request"],old=r["RL"]["answer"],tool=r["forced"],agent=r["parent"],prior=r["prior"])
            a["single"]=original[j]["single"]
        a["keys"]=levels(i,a);rows.append(a)
    if split=="train":bank.close()
    return rows


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(code=sha(__file__),source="02224e67",configs=PARAMS,
         selection="best pooled source-excluded training net fixes then fewer switches, higher shrinkage and KL",
         test_condition="sum development RL correct exceeds previous local RL; one selected candidate per arm",
         levels=["category and local request","part","predicted anatomical side and depth","raw order agreement"]))
    hashes=official.frozen_assets(); train=base.joint.public_rows(base.joint.OLD,"train")
    tr=[r for s in base.SEEDS for r in data("train",s,train,hashes)]
    bank=table(tr);g=np.array([r["g"] for r in tr])
    candidates={a:[] for a in ARMS}
    for mass in sorted({m for m,_ in PARAMS}):
        p,n=estimate(tr,bank,mass)
        for m,b in PARAMS:
            if m!=mass:continue
            for a in ARMS:
                act=switch(p,n,b,a)
                candidates[a].append(dict(m=m,b=b,net=int(g[act].sum()),changed=int(act.sum())))
    sel={a:max(options,key=lambda v:(v["net"],-v["changed"],v["m"],v["b"])) for a,options in candidates.items()}
    save(out/"policy.json",dict(selected=sel,candidates=candidates,table=[[k,v.tolist()] for k,v in bank[0].items()]))
    for split in ("dev","official"):
        items=base.joint.public_rows(base.joint.OLD,"dev") if split=="dev" else load(official.TEST/"items.json")
        if split=="official":check(sha(official.TEST/"items.json")==hashes[official.TEST/"items.json"],"Test features")
        check(not {i["source_group"] for i in items}&{r["group"] for r in tr},"Overlapping split")
        for s in base.SEEDS:
            rows=data(split,s,items,hashes)
            for a,cfg in sel.items():
                p,n=estimate(rows,bank,cfg["m"]);actions=switch(p,n,cfg["b"],a)
                for i,r,change in zip(items,rows,actions,strict=True):
                    ask=r["old_call"]!=bool(change)
                    if ask and r["tool"] is None:
                        check(split=="official" and not r["prior"],"Missing standard output")
                        study.official.observation(i)
                        r["tool"]=r["direct"]
                        if i["observation"]:
                            f=official.TEST/str(s)/"marked"/(i["id"]+".json")
                            rec=load(f)
                            check(rec["id"]==i["id"] and rec["source"]==hashes[official.TEST/"items.json"] and
                                  rec["weight"]==load(official.TEST/f"pred_{s}.json")["adapter_sha256"],"Marked cache")
                            r["tool"]=base.public_raw_choice(base.rotations(rec["scores"]),[base.text_body(o) for o in i["options"]])
                    r[a]=r["tool"] if ask else r["direct"];r[a+"_call"]=ask
                    check(change or r[a]==r["old"],"Answer changed on same action")
            save(out/f"{split}_{s}.json",rows)
        save(out/f"{split}_seal.json",{s:sha(out/f"{split}_{s}.json") for s in base.SEEDS})
        if split=="dev":y=base.targets("dev",items)
        else:
            check(sha(official.GOLD)==hashes[official.GOLD],"Gold binding")
            gold={r["id"]:"ABCD".index(r["answer"]) for r in study.read_jsonl(official.GOLD)}
            check(len(items)==len(gold)==1107 and set(gold)=={i["id"] for i in items},"Test count")
            y=np.array([gold[i["id"]] for i in items])
        stats={};diffs={}
        for s in base.SEEDS:
            rows=load(out/f"{split}_{s}.json")
            hit={a:np.array([r[a] for r in rows])==y for a in ("old","agent",*ARMS)}
            delta=hit["RL"].astype(int)-hit["old"]
            stats[s]=dict(correct={a:int(h.sum()) for a,h in hit.items()},calls=sum(r["RL_call"] for r in rows),
                      old_calls=sum(r["old_call"] for r in rows),changes=sum(r["RL_call"]!=r["old_call"] for r in rows),
                      fixed=int(sum(delta>0)),harmed=int(sum(delta<0)))
            for v in ("old","agent","CE"):diffs.setdefault(v,[]).append(hit["RL"].astype(int)-hit[v])
        save(out/f"{split}_metrics.json",dict(seeds=stats,paired=base._bootstrap(items,{a:np.mean(d,axis=0) for a,d in diffs.items()})))
        if split=="dev" and sum(d.sum() for d in diffs["old"])<=0:
            print("No development gain over local RL; finished at development.",flush=True)
            return


if __name__=="__main__":run(Path(sys.argv[1]))
