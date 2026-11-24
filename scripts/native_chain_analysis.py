"""Fit a complete Agent and paired answer heads for each independently trained native SFT.

Use run_native_chain_replication.py for execution. Only training answers are used by
fit_chain. predict_chain emits option indices without loading development answers.
The final grade joins all frozen chains with the original-question reference answers.
"""
import csv
from pathlib import Path
import time

import numpy as np

import eval_native_gain_gate as upstream
from mirrorframe import native_gain_gate as gate
from mirrorframe import native_outcome_bandit as bandit
import native_semantic_evidence as evidence
import run_semantic_gain_study as previous
from native_chain_scores import SEEDS, check, digest, load, sha, scores_checked
from report_semantic_gain import _bootstrap, _paired

ARMS = ("base", "single", "direct", "visual", "zero", "agent", "RL", "CE")
PAIRS = (("single","base"),("agent","direct"),("agent","single"),("agent","zero"),("RL","agent"),("RL","CE"))
MAIN = ("single-base","agent-single","RL-agent")


def question(item, values):
    raw = gate.rotations([r["direct"] for r in values])
    marked = gate.rotations([r["marked"] for r in values]) if item["observation"] else None
    texts = [evidence.text_body(text) for text in item["options"]]
    direct = gate.public_raw_choice(raw,texts)
    tool = gate.public_raw_choice(marked,texts) if marked is not None else direct
    return upstream.Question(item["id"], item["source_group"],raw,marked,direct,tool,
                             int(np.argmax(values[0]["direct"])),len(texts),len(values))


def questions(out, split, items, seed):
    folder = out/str(seed)/"scores"
    binding = digest(dict(protocol=sha(out/"protocol.json"),seed=seed,split=split))
    records = [load(folder/split/(r["id"]+".json")) for r in items]
    freeze = load(folder/(split+"_freeze.json"))
    check(freeze["sha256"] == digest(records) and freeze["binding"] == binding, "Changed full score cache")
    return [question(r,scores_checked(saved,r,binding)) for r,saved in zip(items,records,strict=True)]


def decisions(items, qs, policy):
    rows = []
    for item,q in zip(items,qs,strict=True):
        check(q.key == item["id"], "Wrong question identity")
        fetched = []
        def fetch():
            if not fetched:
                fetched.append((Path(item["tool_record"]).read_bytes(),q.marked))
            return fetched[0]
        v = gate.predict_one(policy,q.direct,lambda:fetch()[1],raw_choice=q.raw_choice)
        a = evidence.decide(item,q.direct,v.request,v.accepted,fetch)
        check(v.pred == a.v1_idx and len(fetched) == int(a.request), "Action or access mismatch")
        rows.append(dict(id=q.key,source_group=q.group,n=q.choices,options=item["options"],
                         single=q.single,direct=q.raw_choice,visual=v.pred,zero=a.geo_zero_idx,agent=a.parent_idx,
                         request=a.request,available=a.available,side=a.side,source=a.source,
                         base_logits=a.base_logits.tolist(),features=a.features.tolist()))
    return rows


def train_heads(dest,rows,gold,seed,protocol):
    dest.mkdir(parents=True,exist_ok=True)
    y=["ABCD".index(gold[r["id"]]["answer"]) for r in rows]
    base=[r["base_logits"] for r in rows]
    feat=[r["features"] for r in rows]
    dependencies=dict(protocol=protocol,train=digest(rows),gold=digest(y),seed=seed)
    order=None
    complete={}
    for method in ("RL","CE"):
        folder=dest/method
        folder.mkdir(exist_ok=True)
        receipt=folder/"head.json"
        trace=folder/"trace.jsonl.gz"
        if not receipt.exists():
            started=time.monotonic()
            head, stats=previous.write_trace(trace,lambda save:bandit.fit(base,feat,y,method=method,seed=seed,
                                                        on_step=save,keep_steps=False))
            upstream.immutable(receipt,dict(body=head.to_dict(),cost=stats.summary(),seconds=time.monotonic()-started,
                                           depends=dependencies,raw_sha256=sha(trace)))
        saved=load(receipt)
        check(saved["depends"]==dependencies and saved["raw_sha256"]==sha(trace),"Stale trained head")
        model=bandit.Head.from_dict(saved["body"])
        audit=previous.replay(trace,model,rows,y,method,seed)
        cost=saved["cost"]
        check(audit["steps"]==cost["updates"] and audit["samples"]==cost["sampled_answers"]
              and audit["rewarded"]==cost["correct_samples"] and cost["initial_argmax_matches"]==len(rows)
              and cost["changed_updates"]>0 and cost["final_weight_l2"]>0,"Training replay failed")
        check(order in (None,cost["order_sha256"]),"Different RL/CE exposure")
        order=cost["order_sha256"]
        upstream.immutable(folder/"replay.json",audit)
        complete[method]=dict(head=sha(receipt),trace=sha(trace),replay=sha(folder/"replay.json"))
    return complete


def fit_chain(out,items,seed):
    dest=out/str(seed)
    qs=questions(out,"train",items,seed)
    gold=upstream.labels("train",{q.key:q.choices for q in qs})
    policy=upstream.train_policy(qs,gold)
    upstream.immutable(dest/"policy.json",policy.to_dict())
    rows=decisions(items,qs,policy)
    upstream.immutable(dest/"train_features.json",rows)
    heads=train_heads(dest,rows,gold,seed,sha(out/"protocol.json"))
    upstream.immutable(dest/"chain_freeze.json",dict(seed=seed,protocol=sha(out/"protocol.json"),
             scores=sha(dest/"scores/train_freeze.json"),policy=sha(dest/"policy.json"),
             train_features=sha(dest/"train_features.json"),heads=heads))


def validate_chain(out,seed):
    dest=out/str(seed)
    frozen=load(dest/"chain_freeze.json")
    check(frozen["seed"]==seed and frozen["protocol"]==sha(out/"protocol.json")
          and frozen["scores"]==sha(dest/"scores/train_freeze.json") and
          frozen["policy"]==sha(dest/"policy.json") and frozen["train_features"]==sha(dest/"train_features.json"),"Chain changed")
    for m in ("RL","CE"):
        for field,name in [("head","head.json"),("trace","trace.jsonl.gz"),("replay","replay.json")]:
            check(sha(dest/m/name)==frozen["heads"][m][field],"Frozen head or replay changed")
    return sha(dest/"chain_freeze.json")


def predict_chain(out,items,seed,base):
    dest=out/str(seed)
    bind=load(out/"all_chains_frozen.json")
    check(bind["chains"][str(seed)]==validate_chain(out,seed),"Wrong frozen chain")
    qs=questions(out,"dev",items,seed)
    rows=decisions(items,qs,gate.Policy.from_dict(load(dest/"policy.json")))
    heads={m:bandit.Head.from_dict(load(dest/m/"head.json")["body"]) for m in ("RL","CE")}
    preds=[]
    for r in rows:
        pr={k:v for k,v in r.items() if k not in ("features","base_logits","options")}
        pr["base"]=base[r["id"]]
        for m,h in heads.items():
            pr[m]=evidence.choose(h.logits(r["base_logits"],r["features"]),r["options"])
        preds.append(pr)
    upstream.immutable(dest/"dev_predictions.json",preds)
    upstream.immutable(dest/"dev_binding.json",dict(predictions=sha(dest/"dev_predictions.json"),
             chain=bind["chains"][str(seed)],freeze=sha(out/"all_chains_frozen.json"),
             scores=sha(dest/"scores/dev_freeze.json")))


def grade(ordered,gold):
    rows=ordered[0]
    ids=[p["id"] for p in rows]
    check(len(set(ids))==len(ids) and set(gold)==set(ids),"Evaluation denominator mismatch")
    y=np.array(["ABCD".index(gold[k]["answer"]) for k in ids])
    results={}
    deltas={f"{a}-{b}":[] for a,b in PAIRS}
    for seed,data in zip(SEEDS,ordered,strict=True):
        check([(p["id"],p["source_group"],p["n"]) for p in data]==
                  [(p["id"],p["source_group"],p["n"]) for p in rows],"Mismatched seeds/source groups")
        for p in data:
            check(all(type(p[k]) is int and 0<=p[k]<p["n"] for k in ARMS),"Invalid prediction")
            check(p["n"] == gold[p["id"]]["n"] and not (p["available"] and not p["request"]), "Invalid option/status")
        hits={k:np.array([p[k] for p in data])==y for k in ARMS}
        masks={"all":np.ones(len(ids),dtype=bool)}
        for f in sorted({r["family"] for r in gold.values()}):
            masks[f]=np.array([gold[k]["family"]==f for k in ids])
        summaries={}
        for name,mask in masks.items():
            summaries[name]=dict(n=int(mask.sum()),correct={k:int(v[mask].sum()) for k,v in hits.items()},
                 paired={f"{a}-{b}":_paired(hits[a][mask],hits[b][mask]) for a,b in PAIRS})
        results[str(seed)]=dict(groups=summaries,requests=sum(p["request"] for p in data),
                                usable=sum(p["available"] for p in data),side=sum(p["side"] is not None for p in data))
        for a,b in PAIRS:
            deltas[f"{a}-{b}"].append(hits[a].astype(int)-hits[b].astype(int))
    means=_bootstrap(rows,{k:np.mean(series,axis=0) for k,series in deltas.items()})
    consistent={k:bool(all(v.sum()>0 for v in series) and means[k]["ci95_pp"][0]>0) for k,series in deltas.items()}
    end_to_end=all(consistent[k] for k in MAIN)
    return dict(n=len(ids),sources=len({x["source_group"] for x in rows}),seeds=results,seed_mean=means,
                all_positive_and_ci_positive=consistent,stable_development=end_to_end,stable_with_attributable_tool=(end_to_end and consistent["agent-direct"]),
                matched_readout_tool_gain=consistent["agent-direct"],rl_advantage_over_matched_ce=consistent["RL-CE"])


def final_report(out):
    all_freeze=load(out/"all_chains_frozen.json")
    check(all_freeze["chains"]=={str(s):validate_chain(out,s) for s in SEEDS},"Incomplete independent chains")
    ordered=[]
    for s in SEEDS:
        loc=out/str(s)
        b=load(loc/"dev_binding.json")
        check(b["predictions"]==sha(loc/"dev_predictions.json") and b["freeze"]==sha(out/"all_chains_frozen.json")
              and b["chain"]==all_freeze["chains"][str(s)] and b["scores"]==sha(loc/"scores/dev_freeze.json"),"Dev data changed")
        ordered.append(load(loc/"dev_predictions.json"))
    upstream.immutable(out/"predictions_frozen.json",{str(s):sha(out/str(s)/"dev_binding.json") for s in SEEDS})
    check(all(len(rs)==556 for rs in ordered),"Incomplete development response files")
    gold=upstream.labels("dev",{r["id"]:r["n"] for r in ordered[0]})
    summary=grade(ordered,gold)
    dest=out/"delivery"
    dest.mkdir(exist_ok=True)
    upstream.immutable(dest/"metrics.json",summary)
    import io
    from report_semantic_gain import _write
    t=io.StringIO()
    w=csv.writer(t,delimiter="\t",lineterminator="\n")
    w.writerow(("seed","id","source_group","family","gold",*ARMS,"request","available","side"))
    for seed,data in zip(SEEDS,ordered,strict=True):
        for r in data:
            g=gold[r["id"]]; true="ABCD".index(g["answer"])
            w.writerow((seed,r["id"],r["source_group"],g["family"],true,*[r[k] for k in ARMS],r["request"],r["available"],r["side"]))
    _write(dest/"dev_questions.tsv",t.getvalue().encode())
    # Verify emitted integer scores independently from the TSV.
    reread=list(csv.DictReader((dest/"dev_questions.tsv").open(),delimiter="\t"))
    for s in SEEDS:
        rr=[r for r in reread if r["seed"]==str(s)]
        check(len(rr)==len({r["id"] for r in rr})==556 and {a:sum(r[a]==r["gold"] for r in rr) for a in ARMS}
              ==summary["seeds"][str(s)]["groups"]["all"]["correct"],"Independent TSV verification failed")
    lines=["# 三个独立起点的逐阶段开发复验","","人物与动物共用原题回答流程。556 题有历史开发暴露。三次重新训练均保留，来源组配对区间按每题三个种子的均值计算。","",
           "|种子|BASE|原序 SFT|换序 SFT|显式 Agent|回答 RL|匹配监督|","|---|---:|---:|---:|---:|---:|---:|"]
    for s in SEEDS:
        counts=summary["seeds"][str(s)]["groups"]["all"]["correct"]
        lines.append("| "+" | ".join(map(str,[s,*[counts[k] for k in ("base","single","direct","agent","RL","CE")]]))+" |")
    lines.extend(["","|平均配对比较|准确率差（百分点）|来源组 95% 区间|","|---|---:|---:|"])
    for key,entry in summary["seed_mean"].items():
        lo,hi=entry["ci95_pp"]
        lines.append(f"| {key} | {entry['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    verdict=lambda value:"达到" if value else "未达到"
    lines.extend(["",f"原序完整链的三个相邻差值稳定标准{verdict(summary['stable_development'])}。"
                  f"显式 Agent 对同读出工具对照的稳定收益{verdict(summary['matched_readout_tool_gain'])}。"
                  f"合并判断“每一步稳定且工具有可归因增益”{verdict(summary['stable_with_attributable_tool'])}。"
                  f"RL 超过同输入匹配监督的稳定标准{verdict(summary['rl_advantage_over_matched_ce'])}。独立来源泛化仍待检验。",""])
    _write(dest/"README.md","\n".join(lines).encode())
    return summary
