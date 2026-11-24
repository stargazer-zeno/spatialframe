"""Cross-fit the frozen 22-feature decision policy on the historical SFT's training images.

Run from this checkout with OUTPUT, LEGACY_SCORES, PUBLIC_TRAIN_EVIDENCE_GZ and
CHAIN_CHECKOUT. Reads training data only. The checked-in old SFT was trained on
the whole panel. Only the gate and the paired answer heads hold out sources.
"""
import argparse
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import eval_native_gain_gate as gate_eval
from mirrorframe import native_gain_gate as gate
from mirrorframe import native_outcome_bandit as bandit
from mirrorframe.pipeline_full import digest as question_digest
import native_semantic_evidence as evidence
from report_semantic_gain import _bootstrap, _paired
import score_native_gain_gate as score

PUBLIC_SHA = "671588163f8a9e1fadc290f723aa0638a390316249c64ad18485d4d9c6b53012"
OLD_CHAIN = "313a5203f57b156a6c98bdb59adc25a65f6cb397"


def reference_votes(rotations, view):
    """Return per-option mean vote, probability standard deviation, and mean probability."""
    logits = np.asarray([r[view] for r in rotations], dtype=float)
    exp = np.exp(logits - logits.max(1, keepdims=True))
    p = exp / exp.sum(1, keepdims=True)
    aligned = np.empty_like(p)
    for i, r in enumerate(rotations):
        aligned[i, r["original_slot"]] = p[i]
    top = aligned == aligned.max(axis=1, keepdims=True)
    votes = (top / top.sum(1, keepdims=True)).mean(0)
    return votes, aligned.std(0, ddof=0), aligned.mean(0)


def public_match(row, item):
    score.check(row["id"] == item["id"] and row["source_group"] == item["source_group"]
                and row["image_sha256"] == item["image_sha256"]
                and row["question_sha256"] == question_digest(item["question"]),
                "Animal evidence bound to another item")
    score.check(row["evidence_verified"] is False and not {"answer","gold","parent","direct"} & row.keys(),
                "Expected a public machine-estimated observation")
    idx = row["unique_match_option"]
    _, sides, depths = evidence.semantic_axes(item["options"])
    ids = [("left" if s == 1 else "right") + ("_front" if d == 1 else "_hind")
           for s,d in zip(sides,depths,strict=True)]
    score.check(set(zip(sides,depths)) == {(-1,-1),(-1,1),(1,-1),(1,1)}, "Invalid anatomical task")
    box = row["target_box"]
    hit = [k for k,(x,y) in row["paw_centers"].items() if box and box[0]<=x<=box[2] and box[1]<=y<=box[3]]
    name = hit[0] if len(hit) == 1 else None
    score.check(row["matched_anatomy"] == name and idx == (ids.index(name) if name is not None else None),
                "Unique foot/box intersection changed")
    return idx


def extend(old, options, match, raw_stats, marked_stats):
    base = old.base_logits.copy()
    _, sides, depths = evidence.semantic_axes(options)
    n = len(options)
    anatomical = np.zeros((n,3))
    if match is not None:
        base[match] += 1.0 + float(np.ptp(base))
        anatomical = np.column_stack((sides==sides[match],depths==depths[match],np.arange(n)==match))
    mark = (np.zeros(n), np.zeros(n)) if marked_stats is None else marked_stats[:2]
    features = np.column_stack((old.features, anatomical, *raw_stats[:2], *mark))
    answer = evidence.choose(base,options)
    score.check(answer == (old.parent_idx if match is None else match) and features.shape == (n,22),
                "Enhanced geometric parent or option axis changed")
    return base, features, answer


def load_heads(path):
    for name in ("native_chain_analysis.py","native_chain_scores.py"):
        content = subprocess.check_output(["git","-C",str(path),"show",OLD_CHAIN+":scripts/"+name])
        score.check((path/"scripts"/name).read_bytes() == content,"Upstream head implementation changed")
    sys.path.append(str(path/"scripts"))
    from native_chain_analysis import train_heads
    return train_heads


def totals(rows, gold):
    y = np.array(["ABCD".index(gold[r["id"]]["answer"]) for r in rows])
    keys = ["single","direct","old","joint"] + [f"{m}_{s}" for s in bandit.SEEDS for m in ("RL","CE")]
    h = {k:np.array([r[k] for r in rows]) == y for k in keys}
    groups = {"all": np.ones(len(rows),dtype=bool)}
    for f in ("human2","animal2","animal4"):
        groups[f] = np.array([gold[r["id"]]["family"] == f for r in rows])
    groups["matched"] = np.array([r["match"] is not None for r in rows])
    groups["fallback"] = ~groups["matched"]
    groups["animal4_fallback"] = groups["animal4"] & groups["fallback"]
    result = {}
    for name, mask in groups.items():
        pairs = {"joint-old":_paired(h["joint"][mask],h["old"][mask])}
        for s in bandit.SEEDS:
            for a,b in ((f"RL_{s}","joint"),(f"RL_{s}",f"CE_{s}")):
                pairs[a+"-"+b]=_paired(h[a][mask],h[b][mask])
        result[name] = dict(n=int(mask.sum()), correct={k:int(hit[mask].sum()) for k,hit in h.items()},paired=pairs)
    hr=np.mean([h[f"RL_{s}"] for s in bandit.SEEDS],axis=0)
    hc=np.mean([h[f"CE_{s}"] for s in bandit.SEEDS],axis=0)
    contrasts={"joint-minus-old":h["joint"].astype(int)-h["old"],"RLmean-minus-joint":hr-h["joint"],"RLmean-minus-CEmean":hr-hc}
    return dict(groups=result,seed_mean_intervals=_bootstrap(rows,contrasts))


def main(out, views, public, chain):
    score.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Training diagnostic is CPU only")
    out.mkdir(parents=True,exist_ok=True)
    train_heads=load_heads(chain)
    public_bytes=gzip.decompress(public.read_bytes())
    score.check(hashlib.sha256(public_bytes).hexdigest()==PUBLIC_SHA,"Changed public animal evidence")
    animals=score.by_id(json.loads(public_bytes))
    items=score.load(views/"train_input.json")
    qs, scores_sha=gate_eval.read_inputs(views,"train",False)
    score.check(len(items)==len(qs)==2247 and len(animals)==674,"Wrong training inventory")
    gold=gate_eval.labels("train",{q.key:q.choices for q in qs})
    groups=[q.group for q in qs]
    bind=score.sha(views/"protocol.json")
    spec=dict(source=score.sha(Path(__file__)), old_chain=OLD_CHAIN, cohort=len(items), fold_seed=gate.SEED,
              upstream_scores=scores_sha, upstream_protocol=bind, animal_evidence=PUBLIC_SHA,
              train_gold=score.sha(gate_eval.TRAIN/"train_gold.jsonl"), optimization_seeds=list(bandit.SEEDS),
              scope="held-source gate and answer heads; shared upstream SFT trained on all 2247 questions")
    gate_eval.immutable(out/"protocol.json",spec)
    sampled={}
    for i,(q,item) in enumerate(zip(qs,items,strict=True)):
        score.check(q.key==item["id"] and q.group==item["source_group"],"Training source mismatch")
        rec=score.load(views/"scores"/"train"/(q.key+".json"))
        score.check_saved(item,rec,bind)
        raw=reference_votes(rec["rotations"],"direct")
        marked=reference_votes(rec["rotations"],"marked") if q.marked is not None else None
        score.check(np.allclose(q.direct.probs,raw[2],atol=1e-12,rtol=0) and
                    (marked is None or np.allclose(q.marked.probs,marked[2],atol=1e-12,rtol=0)),
                    "Rotated semantic probabilities disagree with the historical scorer")
        eligible=item["category"]=="animal" and len(item["options"])==4
        score.check(eligible == (q.key in animals), "Incomplete animal observation coverage")
        matched=public_match(animals[q.key],item) if eligible else None
        sampled[i]=(raw,marked,eligible,matched)
    print("bound training views",len(sampled),flush=True)
    evidence.file_hash=lru_cache(maxsize=None)(evidence.file_hash)
    evidence.transport_digest=lru_cache(maxsize=None)(evidence.transport_digest)
    evidence.read=lru_cache(maxsize=None)(evidence.read)
    @lru_cache(maxsize=None)
    def record(i):
        return Path(items[i]["tool_record"]).read_bytes()
    @lru_cache(maxsize=None)
    def decision(i,requested,accepted):
        q=qs[i];item=items[i]
        obj=evidence.decide(item,q.direct,requested,accepted,lambda:(record(i),q.marked))
        rawstats,markstats,eligible,matched=sampled[i]
        base,x,parent=extend(obj,item["options"],matched,rawstats,markstats if obj.request or eligible else None)
        return dict(id=q.key,source_group=q.group,n=q.choices,options=item["options"],direct=q.raw_choice,
                    single=q.single,old=obj.parent_idx,joint=parent,match=matched,
                    request=bool(obj.request or eligible),base_logits=base.tolist(),features=x.tolist())
    def build(i,policy):
        q=qs[i]
        visual=gate.predict_one(policy,q.direct,lambda:q.marked,raw_choice=q.raw_choice)
        return decision(int(i),visual.request,visual.accepted)
    predictions=[]
    for k,(train,held) in enumerate(gate.group_folds(groups)):
        folder=out/f"fold_{k}";folder.mkdir(exist_ok=True)
        score.check(not ({groups[i] for i in train} & {groups[i] for i in held}), "Source leaked across fold")
        tq=[qs[i] for i in train]; tgold={q.key:gold[q.key] for q in tq}
        gate_model=gate_eval.train_policy(tq,tgold)
        gate_eval.immutable(folder/"gate.json",gate_model.to_dict())
        training=[build(i,gate_model) for i in train]; evaluation=[build(i,gate_model) for i in held]
        cut={"train":[r["id"] for r in training],"held":[r["id"] for r in evaluation],"gate":score.sha(folder/"gate.json"),
             "run":score.sha(out/"protocol.json")}
        gate_eval.immutable(folder/"partition.json",cut)
        result=[{a:v for a,v in r.items() if a not in ("base_logits","features","options")} | {"fold":k} for r in evaluation]
        for seed in bandit.SEEDS:
            branch=folder/str(seed)
            heads=train_heads(branch,training,tgold,seed,score.sha(folder/"partition.json"))
            gate_eval.immutable(branch/"checked_heads.json",heads)
            for kind in ("RL","CE"):
                head=bandit.Head.from_dict(score.load(branch/kind/"head.json")["body"])
                for i,r in enumerate(evaluation):
                    result[i][f"{kind}_{seed}"]=evidence.choose(head.logits(r["base_logits"],r["features"]),r["options"])
        gate_eval.immutable(folder/"held_predictions.json",result)
        predictions.extend(result)
        print("fold",k,"completed",len(result),flush=True)
    predictions.sort(key=lambda r:r['id'])
    score.check(len(predictions)==len({r["id"] for r in predictions})==2247,"Incomplete held source predictions")
    gate_eval.immutable(out/"held_predictions.json",predictions)
    summary=totals(predictions,gold);gate_eval.immutable(out/"metrics.json",summary)
    print(json.dumps(summary["groups"]["all"]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for argument in ("output","scores","public","chain"):
        parser.add_argument(argument,type=Path)
    args=parser.parse_args()
    main(args.output,args.scores,args.public,args.chain)
