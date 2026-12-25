"""Seal-aware MQ14 scorer. No inference or model access.

Run mq14_read.py SPLIT_DIR NEW_JSON [--prior MQ13] from the repository root.
Both models must be sealed before label access. A dev run can additionally
replay MQ13 direct scores for exactly the three shared conditions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump
from mq10_crops import REVISIONS
from mq13_data import LETTERS, SEED, TRAIN
from mq13_read import load_scores as prior_logits
from mq14_data import MODES, PER_GROUP, require
from mq14_methods import methods
from mq14_stats import summarize, VARIANTS

SIZES = {"dev": (32,16), "hold": (17,10)}


def metadata(root, name):
    return json.loads((root / (name+".json")).read_bytes())


def manifest(plan, name):
    cfg = metadata(plan, name+".seal")
    require(cfg["code"] == digest(Path(__file__).with_name("mq14_data.py"))
            and cfg["train"] == TRAIN and cfg["seed"] == SEED, "Plan version changed")
    for file, signature in cfg["files"].items():
        require(digest(plan/file)==signature, "Plan digest mismatch")
    groups, _ = SIZES[cfg["split"]]
    require(cfg["n"]==groups*PER_GROUP, "Plan length changed")
    return cfg


def load_model(run, name, plan):
    root = run/"gpu"/name
    seal = metadata(root,"seal")
    files = {"config.json","logits.jsonl","throughput.json","cost.json"}
    require(set(seal["files"]) == files, "Incomplete model seal")
    for file, h in seal["files"].items():
        require(digest(root/file)==h, "Score digest mismatch")
    c = metadata(root,"config")
    require(c["model"]==name and c["revision"]==REVISIONS[name] and c["seed"]==SEED
            and c["code"]==digest(Path(__file__).with_name("mq14_infer.py"))
            and c["labels"]==list(LETTERS) and c["jobs"]==plan["files"]["public.jsonl"]
            and c["split"]==plan["split"] and c["pixels"]==[65536,196608]
            and c["batch"]==4 and c["dtype"]=="bfloat16", "Inference settings changed")
    rows = checked(root,"logits.jsonl","seal.json")
    require(len(rows)==plan["n"]==seal["n"]
            and all(i==r["index"] for i,r in enumerate(rows)), "Logit order or length mismatch")
    z = np.asarray([r["scores"] for r in rows],dtype=np.float64)
    require(z.shape==(len(rows),4) and np.isfinite(z).all(),"Invalid logits")
    cost = metadata(root,"cost")
    require(set(cost)==set(map(str,range(23))),"Incomplete timing")
    require(all(x["contexts"]==plan["n"]//PER_GROUP*8 for x in cost.values())
            and sum(x["image_tokens"] for x in cost.values())==seal["visual_tokens"]
            and sum(x["input_tokens"] for x in cost.values())==seal["input_tokens"],
            "Token count mismatch")
    usage = {k:seal[k] for k in ("n","elapsed","input_tokens","visual_tokens","peak")}
    usage["first_four"] = metadata(root,"throughput")
    usage["arms"] = {tag:cost[str(i)] for i,tag in enumerate((*MODES,"single_0_1","single_2_3"))}
    return z.reshape(-1,PER_GROUP,4), usage


def labels(plan, split):
    cfg = manifest(plan,"labels")
    rows = checked(plan,"labels.jsonl","labels.seal.json")
    g,k = SIZES[split]
    require(cfg["split"]==split and len(rows)==cfg["n"], "Misaligned labels")
    groups = metadata(plan,"split")
    cluster = np.asarray(groups["cluster_ids"])
    donor = np.asarray(groups["donors"])
    require(cluster.shape==(g,) and len(set(cluster))==k and
            len(set(groups["selected"]))==g and np.array_equal(np.sort(donor),np.arange(g))
            and (cluster[donor]!=cluster).all(), "Bad split or donor pairing")
    for i,r in enumerate(rows):
        group,j = divmod(i,PER_GROUP)
        mode = MODES[j//8] if j < 8*len(MODES) else "single"
        require((r["mode"],r["group"],r["cluster"])==(mode,group,cluster[group])
                and sorted(r["ordered"])==[0,1,2,3], "Bad answer order")
        if mode=="single":
            t = j-8*len(MODES)
            require((r["view"],r["rotation"],r["gold"])==(t//4+1,t%4,-1),
                    "Misaligned single-view prompts")
            original = rows[group*PER_GROUP]["ordered"]
            require(r["ordered"]==original[t%4:]+original[:t%4], "Rotation mismatch")
        else:
            v = j%8//2
            perm = [0,3,2,1] if group%2==0 else [2,1,0,3]
            source = perm[v] if mode.startswith("swap") else v
            a = rows[group*PER_GROUP+2*source+j%2]
            base = rows[group*PER_GROUP+j%8]
            order = base["ordered"]
            if mode.startswith("roll"):
                order = order[1:]+order[:1]
            require(r["view"]==v+1 and r["source_view"]==source+1 and
                    r["side"]==("left","right")[j%2] and r["source"]==a["original"]
                    and r["original"]==base["original"] and r["gold"]==a["gold"]
                    and order==r["ordered"],"Wrong source or semantic target")
    order = np.array([r["ordered"] for r in rows]).reshape(g,PER_GROUP,4)
    gold = np.array([r["gold"] for r in rows]).reshape(g,PER_GROUP)
    y = {m:gold[:,i*8:(i+1)*8] for i,m in enumerate(MODES)}
    require(((y["full"]!=y["swap"]).sum(1)==4).all(), "Unexpected change count")
    return y, order, cluster, groups


def align(z, order):
    require(z.shape==order.shape and z.shape[1:]==(PER_GROUP,4), "Incompatible scores")
    values = np.take_along_axis(z,order.argsort(-1),axis=-1)
    panels = {mode:values[:,8*i:8*(i+1)] for i,mode in enumerate(MODES)}
    return panels, values[:,-16:].reshape(-1,4,4,4)


def decide(stats, split):
    comparisons = stats["route_vs"]["full"]
    required = {"clear","direct","mean_masks","mask_query","neighbor","neighbor_joint",
                "single","single_joint","reverse"}
    require(set(comparisons)==required,"Missing control")
    gray, donor = (stats["evidence"][m] for m in ("gray","donor"))
    signal = gray["ci"][0] > 0 if split=="dev" else gray["mean"] > 0
    signal = signal and donor["mean"] > 0
    if split=="dev":
        success = all(v["mean"]>=.05 and v["ci"][0]>0 for v in comparisons.values())
    else:
        success = all(v["mean"]>0 for v in comparisons.values())
    worst = min(v["mean"] for v in comparisons.values())
    return dict(evidence=signal, route=success, minimum_gain_pp=100*worst,
                strongest=sorted(k for k,v in comparisons.items() if v["mean"]==worst))


def check_repeat(prior, model, z):
    prev = prior_logits(prior,model).reshape(32,6,8,4)
    out = {}
    for key,j in zip(VARIANTS,(0,4,5)):
        i = MODES.index(key)
        a = z[:,8*i:8*(i+1)]
        b = prev[:,j]
        def prediction(x):
            winners = x==x.max(-1,keepdims=True)
            return np.where(winners.sum(-1)==1,x.argmax(-1),-1)
        out[key] = dict(exact=bool(np.array_equal(a,b)),
                        max_abs_logit_diff=float(abs(a-b).max()),
                        different_top=int((prediction(a)!=prediction(b)).sum()))
    return out


def score(run, prior=None):
    plan = run/"plan"
    public = manifest(plan,"public")
    split = public["split"]
    if prior is not None:
        require(split=="dev","No matched comparison on hold")
    sealed = {name:load_model(run,name,public) for name in REVISIONS}
    y,order,cluster,groups = labels(plan,split)
    out = dict(split=split,inputs=public["files"]["public.jsonl"],
               donor_shared_option_counts=groups["shared_words"],models={})
    for model,(raw,usage) in sealed.items():
        s,single = align(raw,order)
        result = {variant:methods(s,single,variant) for variant in VARIANTS}
        stats = summarize(s,y,cluster,result,single)
        stats["cost"] = usage
        stats["gate"] = decide(stats,split)
        if prior is not None:
            stats["repeat"] = check_repeat(prior,model,raw)
        out["models"][model] = stats
    for key in ("evidence","route"):
        out[key] = all(m["gate"][key] for m in out["models"].values())
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--prior",type=Path)
    args = p.parse_args()
    report = score(args.run,args.prior)
    dump(args.output,report)
    print(args.output.resolve(), report["split"])
    for name,r in report["models"].items():
        print(name,"correct /",8*r["groups"],{k:v["correct"] for k,v in r["methods"]["full"].items()})
        print("route gain versus strongest (pp)",r["gate"])
        print("evidence difference", {k:(d["mean"],d["ci"]) for k,d in r["evidence"].items()})
