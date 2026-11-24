"""Grade the single preregistered joint-evidence candidate after all blind predictions are frozen.

Given three seed-ordered, gold-free prediction tables and 556 development answers, report
separate source-paired changes, coverage and actual errors for each anatomical subgroup.
"""
import csv
import io
import json
from pathlib import Path

import numpy as np

from eval_native_gain_gate import labels, immutable
from native_chain_scores import SEEDS, check, load, sha
from report_semantic_gain import _bootstrap, _paired, _write

ARMS=("base","single","direct","visual","zero","old_agent","old_RL","old_CE","agent","RL","CE")
PAIRS=(("single","base"),("agent","single"),("agent","direct"),("RL","agent"),("RL","CE"),
       ("agent","old_agent"),("RL","old_RL"),("CE","old_CE"),("old_agent","single"),
       ("old_agent","direct"),("old_RL","old_agent"),("old_RL","old_CE"))
COUNTERS=("old_request","old_available","target_request","extra_target_request","pose_request",
          "request","available","matched")


def aggregate(predictions,gold):
    rows=predictions[0]
    ids=[r["id"] for r in rows]
    check(len(set(ids))==len(ids) and set(ids)==set(gold),"Different scoring identities")
    y=np.array(["ABCD".index(gold[k]["answer"]) for k in ids])
    groups={"all":np.ones(len(rows),dtype=bool)}
    for family in sorted({r["family"] for r in gold.values()}):
        groups[family]=np.array([gold[k]["family"]==family for k in ids])
    groups["matched"]=np.array([r["matched"] for r in rows],dtype=bool)
    groups["fallback"]=~groups["matched"]
    animal4=np.array([gold[k]["family"]=="animal4" for k in ids])
    groups["animal4_matched"]=animal4 & groups["matched"]
    groups["animal4_fallback"]=animal4 & groups["fallback"]
    delta={f"{a}-{b}":[] for a,b in PAIRS}
    detail={}
    for seed,result in zip(SEEDS,predictions,strict=True):
        check([(r["id"],r["source_group"],r["matched"],r["n"]) for r in result]==
              [(r["id"],r["source_group"],r["matched"],r["n"]) for r in rows],"Different subjects across seeds")
        for r in result:
            check(all(type(r[m]) is int and 0<=r[m]<r["n"] for m in ARMS),"Invalid frozen answer")
            check(r["n"]==gold[r["id"]]["n"] and (r["matched"] or r["agent"]==r["old_agent"]),"Grouping or fallback changed")
        hit={m:np.array([r[m] for r in result])==y for m in ARMS}
        detail[str(seed)]={}
        for g,mask in groups.items():
            detail[str(seed)][g]=dict(n=int(mask.sum()),correct={m:int(v[mask].sum()) for m,v in hit.items()},
                 paired={f"{a}-{b}":_paired(hit[a][mask],hit[b][mask]) for a,b in PAIRS},
                 deployment={key:int(sum(bool(r[key]) and belongs for r,belongs in zip(result,mask,strict=True))) for key in COUNTERS})
        for a,b in PAIRS:
            delta[a+"-"+b].append(hit[a].astype(float)-hit[b].astype(float))
    overall_means={name:np.mean(v,axis=0) for name,v in delta.items()}
    means={}
    for name,mask in groups.items():
        if mask.any():
            means[name]=_bootstrap([r for r,ok in zip(rows,mask,strict=True) if ok],
                                   {k:v[mask] for k,v in overall_means.items()})
    repeated={k:all(a.sum()>0 for a in data) and means["all"][k]["ci95_pp"][0]>0 for k,data in delta.items()}
    repeated={k:bool(v) for k,v in repeated.items()}
    chain=all(repeated[k] for k in ("single-base","agent-single","RL-agent"))
    return dict(n=len(rows),sources=len({r["source_group"] for r in rows}),seeds=detail,mean_paired=means,
                consistent=repeated,adjacent_stable=chain,same_readout_tool_stable=repeated["agent-direct"],
                stable_with_tool_attribution=chain and repeated["agent-direct"],rl_above_supervision=repeated["RL-CE"])


def report(run):
    import run_native_joint_evidence as experiment
    experiment.verify_freeze(run)
    freeze=load(run/"blind_freeze.json")
    check(freeze["chains"]==sha(run/"heads_freeze.json") and freeze["development"]==sha(run/"public_dev_freeze.json"),
          "Incomplete public evidence or weights")
    ordered=[]
    for seed in SEEDS:
        path=run/str(seed)/"dev_predictions.json"
        check(sha(path)==freeze["predictions"][str(seed)],"Blinded prediction changed")
        ordered.append(load(path))
    check(all(len(rows)==556 for rows in ordered),"Incomplete official-development question denominator")
    # This single call is the first access to the development labels by this experiment.
    gold=labels("dev",{r["id"]:r["n"] for r in ordered[0]})
    metrics=aggregate(ordered,gold)
    metrics["cost"]=load(run/"public_dev_freeze.json")["cost"]
    metrics["head_costs"]={str(s):{m:dict(seconds=load(run/str(s)/m/"head.json")["seconds"],
          training=load(run/str(s)/m/"head.json")["cost"]) for m in ("RL","CE")} for s in SEEDS}
    dest=run/"delivery";dest.mkdir(exist_ok=True)
    immutable(dest/"metrics.json",metrics)
    buf=io.StringIO(); w=csv.writer(buf,delimiter="\t",lineterminator="\n")
    w.writerow(("seed","id","source_group","family","n","gold",*ARMS,*COUNTERS))
    for s,rows in zip(SEEDS,ordered,strict=True):
        for r in rows:
            g=gold[r["id"]]
            w.writerow((s,r["id"],r["source_group"],g["family"],r["n"],"ABCD".index(g["answer"]),
                       *[r[k] for k in ARMS],*[int(r[k]) for k in COUNTERS]))
    _write(dest/"dev_questions.tsv",buf.getvalue().encode())
    with (dest/"dev_questions.tsv").open() as f:
        table=list(csv.DictReader(f,delimiter="\t"))
    for seed in SEEDS:
        group=[r for r in table if r["seed"]==str(seed)]
        check(len({r["id"] for r in group})==len(group)==556 and {a:sum(r[a]==r["gold"] for r in group) for a in ARMS}==
              metrics["seeds"][str(seed)]["all"]["correct"],"Independent integer scoring mismatch")
    lines=["# 增强人物姿态和动物足端证据的三种子开发结果","","556 道历史开发原题。人物、动物共用同一个 22 维回答头。六个训练头、三个原始上游以及开发观察和逐题预测均在加载答案前冻结。","",
           "|种子|BASE|原序 SFT|换序 SFT|原 Agent|原 RL|原 CE|增强 Agent|增强 RL|匹配监督|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SEEDS:
        counts=metrics["seeds"][str(s)]["all"]["correct"]
        lines.append("| "+" | ".join(map(str,[s,*[counts[k] for k in ("base","single","direct","old_agent","old_RL","old_CE","agent","RL","CE")]]))+" |")
    lines.extend(["","|配对比较|三种子平均增减题数|准确率差（百分点）|来源组 95% 区间|","|---|---:|---:|---:|"])
    for key,v in metrics["mean_paired"]["all"].items():
        lo,hi=v["ci95_pp"]
        lines.append(f"| {key} | {v['delta_questions']:+.2f} | {v['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    outcome=lambda x:"达到" if x else "未达到"
    lines+=["",f"相邻收益预登记标准{outcome(metrics['adjacent_stable'])}。同读出工具归因{outcome(metrics['same_readout_tool_stable'])}，综合判据{outcome(metrics['stable_with_tool_attribution'])}。RL 超过同输入监督的标准{outcome(metrics['rl_above_supervision'])}。本次开发结果有历史来源暴露。","",
            "逐题、命中和回退、各域与纠错致错见 dev_questions.tsv 和 metrics.json。已有图片/工具评分跨种子只共享同一份物理图像，三套独立模型的真实概率各自保留。新增回答头训练和评分使用 CPU。",""]
    _write(dest/"README.md","\n".join(lines).encode())
    return metrics
