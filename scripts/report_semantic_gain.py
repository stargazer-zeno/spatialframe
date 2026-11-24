"""Grade a frozen native semantic Agent and three paired answer-head seeds on development.

Invoke with RUN after all heads and development predictions were saved. The head
freeze and prediction bytes must match their binding before any development gold
is opened. Publications go to RUN/delivery. No official test input is used.
"""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np


SEEDS = (20261125, 20261126, 20261127)
STATIC = ("single", "direct", "visual_agent", "geo_zero", "parent")
HEADS = tuple(f"{arm}_{s}" for s in SEEDS for arm in ("RL","CE"))
METHODS = STATIC + HEADS + tuple(f"{name}_prior" for name in HEADS)
DRAW_SEED = 20260920
DRAWS = 2000
LABELS = {
    "single":"原顺序原图 SFT", "direct":"循环平均原图 SFT", "visual_agent":"置信度门控 Agent",
    "geo_zero":"同调用、清零几何", "parent":"显式几何 Agent",
}


def verify_predictions(rows, expected_n):
    if not isinstance(rows, list) or len(rows) != expected_n:
        raise ValueError("Incomplete development predictions")
    unique = set()
    for p in rows:
        n, key = p["n"], p["id"]
        if type(n) is not int or n not in (2,4) or not isinstance(key,str) or not key or key in unique:
            raise ValueError("Duplicate identity or invalid option count")
        if not isinstance(p["source_group"],str) or not p["source_group"]:
            raise ValueError("Missing source group")
        unique.add(key)
        for name in METHODS:
            if type(p[name]) is not int or not 0 <= p[name] < n:
                raise ValueError("Invalid option for " + str((key, name)))
        for name in ("available","request"):
            if p[name] not in (0,1) or type(p[name]) not in (bool,int):
                raise ValueError("Invalid tool status")
        if p["available"] and not p["request"]:
            raise ValueError("Usable tool response without request")
        if "side" not in p:
            raise ValueError("Missing semantic observation field")
    return rows


def _paired(a, b):
    fixed = int(np.count_nonzero(a & ~b))
    harmed = int(np.count_nonzero(~a & b))
    return dict(fixed=fixed, harmed=harmed, net=fixed-harmed)


def _vectors(hit):
    delta = {}
    def contrast(a,b):
        k = a + "-" + b
        if k not in delta:
            delta[k] = hit[a].astype(float) - hit[b]
        return k
    for a, b in (("direct","single"),("visual_agent","direct"),("geo_zero","direct"),
                 ("parent","single"),("parent","direct"),("parent","geo_zero"),("parent","visual_agent")):
        contrast(a,b)
    for arm in ("RL","CE"):
        for other in ("parent","single","direct","self_prior", *(("CE",) if arm=="RL" else ())):
            keys = []
            for seed in SEEDS:
                a = f"{arm}_{seed}"
                b = f"CE_{seed}" if other=="CE" else (a+"_prior" if other=="self_prior" else other)
                keys.append(contrast(a,b))
            delta[arm+"_mean-"+other] = np.mean([delta[k] for k in keys],axis=0)
    return delta


def _bootstrap(rows, delta):
    """Resample source groups, sharing the same draw across every arm and seed."""
    source, index = np.unique([p["source_group"] for p in rows], return_inverse=True)
    names = list(delta)
    values = np.column_stack([np.ones(len(rows)), *(delta[k] for k in names)])
    by_source = np.zeros((len(source),values.shape[1]))
    np.add.at(by_source,index,values)
    rng = np.random.default_rng(DRAW_SEED)
    chunks = []
    for _ in range(DRAWS//50):
        group_draws = rng.integers(0,len(source),size=(50,len(source)))
        totals = by_source[group_draws].sum(axis=1)
        chunks.append(100*totals[:,1:]/totals[:,0,None])
    ci = np.quantile(np.concatenate(chunks),[.025,.975],axis=0)
    return {k:dict(delta_questions=float(delta[k].sum()),delta_pp=100*float(delta[k].mean()),
                   ci95_pp=ci[:,j].tolist()) for j,k in enumerate(names)}


def _group(rows, hit, mask):
    where = np.flatnonzero(mask)
    pairs = {}
    def compare(a,b):
        pairs[a+"-"+b]=_paired(hit[a][mask],hit[b][mask])
    for a,b in (("direct","single"),("visual_agent","direct"),("geo_zero","direct"),
                ("parent","single"),("parent","direct"),("parent","geo_zero"),("parent","visual_agent")):
        compare(a,b)
    for seed in SEEDS:
        r, c = f"RL_{seed}",f"CE_{seed}"
        for a,b in ((r,"parent"),(c,"parent"),(r,c),(r,r+"_prior"),(c,c+"_prior")):
            compare(a,b)
    counts = {name:int(hit[name][mask].sum()) for name in METHODS}
    return dict(n=len(where),sources=len({rows[i]["source_group"] for i in where}),correct=counts,
                paired_counts=pairs,requests=sum(int(rows[i]["request"]) for i in where),
                available=sum(int(rows[i]["available"]) for i in where),
                side_observations=sum(rows[i]["side"] in ("left","right") for i in where))


def grade(rows,gold):
    if set(gold)!={r["id"] for r in rows}:
        raise ValueError("Gold identity mismatch")
    g=[gold[r["id"]] for r in rows]
    if any(z["n"]!=p["n"] or z["answer"] not in tuple("ABCD"[:p["n"]]) for z,p in zip(g,rows)):
        raise ValueError("Gold option contract mismatch")
    families=np.array([z["family"] for z in g])
    if not set(families).issubset({"human2","animal2","animal4"}):
        raise ValueError("Unknown development family")
    y=np.array(["ABCD".index(z["answer"]) for z in g])
    hit={name:np.array([p[name] for p in rows])==y for name in METHODS}
    masks={"all":np.ones(len(rows),dtype=bool)}
    for fam in sorted(set(families)):
        masks[str(fam)]=families==fam
    if any(np.char.startswith(families,"animal")):
        masks["animal"]=np.char.startswith(families,"animal")
    grouped={k:_group(rows,hit,mask) for k,mask in masks.items()}
    intervals=_bootstrap(rows,_vectors(hit))
    def positive(k):
        return intervals[k]["ci95_pp"][0] > 0
    per_seed = {}
    for s in SEEDS:
        rp = intervals[f"RL_{s}-parent"]
        rc = intervals[f"RL_{s}-CE_{s}"]
        per_seed[str(s)] = dict(rl_over_parent=rp["delta_questions"]>0, rl_parent_lower95_pp=rp["ci95_pp"][0],
                                rl_parent_interval_positive=positive(f"RL_{s}-parent"),
                                rl_over_ce=rc["delta_questions"]>0, rl_ce_lower95_pp=rc["ci95_pp"][0],
                                rl_ce_interval_positive=positive(f"RL_{s}-CE_{s}"))
    # All three seeds share ONE upstream SFT and ONE Agent on ONE historical dev split.
    all_rl_up=all(p["rl_over_parent"] for p in per_seed.values())
    same_parent_pass=(intervals["parent-direct"]["delta_questions"]>0 and all_rl_up
                      and positive("parent-direct") and positive("RL_mean-parent"))
    criteria=dict(per_seed=per_seed, parent_over_matched_direct=intervals["parent-direct"]["delta_questions"]>0,
                  parent_direct_lower95_pp=intervals["parent-direct"]["ci95_pp"][0], all_rl_over_parent=all_rl_up,
                  shared_parent_dev_adjacent_criteria=bool(same_parent_pass),
                  rl_over_ce_all_seeds=all(p["rl_over_ce"] for p in per_seed.values()),
                  rl_mean_ce_lower_positive=positive("RL_mean-CE"),
                  full_independent_pipeline_seeds_evaluated=False, independent_source_evaluated=False,
                  stable_full_pipeline_established=False)
    return dict(groups=grouped,comparisons=intervals,criteria=criteria,bootstrap=dict(unit="source_group",
                draws=DRAWS,seed=DRAW_SEED,across_seeds="question-aligned seed mean before source resampling"))


def tsv(rows,gold):
    out=io.StringIO()
    keys=["id","source_group","family","n","gold","request","available","side",*METHODS]
    w=csv.DictWriter(out,fieldnames=keys,delimiter="\t",lineterminator="\n")
    w.writeheader()
    for p in rows:
        z=gold[p["id"]]
        record={k:p[k] for k in ("id","source_group","n","request","available","side")}
        record.update(gold=z["answer"],family=z["family"])
        record.update({m:"ABCD"[p[m]] for m in METHODS})
        w.writerow(record)
    return out.getvalue()


def markdown(metrics):
    groups=metrics["groups"];all_=groups["all"]; comps=metrics["comparisons"]; c=metrics["criteria"]
    cols=[("all","全部"),("human2","人物"),("animal","动物"),("animal2","动物二选"),("animal4","动物四选")]
    cols=[(k,label) for k,label in cols if k in groups]
    lines=["# 共享视觉证据 Agent 和回答头开发评价","","用于核查冻结的逐题回答、按来源组重抽样的配对区间及三种子重复结果。",
           "",f"完整开发分母为 {all_['n']} 题、{all_['sources']} 个来源组。显式 Agent 请求工具 {all_['requests']} 次，获得可用观察 {all_['available']} 次，收到明确侧别 {all_['side_observations']} 次。","",
           "| 方法 | "+" | ".join(f"{label}（{groups[k]['n']}）" for k,label in cols)+" |",
           "|---|"+"---:|"*len(cols)]
    for name in (*STATIC,*HEADS):
        lines.append("| "+LABELS.get(name,name)+" | "+" | ".join(str(groups[k]["correct"][name]) for k,_ in cols)+" |")
    lines += ["","| 配对比较 | 纠正 | 致错 | 准确率差（百分点） | 配对 95% 区间 |",
              "|---|---:|---:|---:|---:|"]
    comparisons=["parent-direct","parent-geo_zero",*[f"RL_{s}-parent" for s in SEEDS],
                 *[f"RL_{s}-CE_{s}" for s in SEEDS],"RL_mean-parent","RL_mean-CE"]
    for k in comparisons:
        v=comps[k];lo,hi=v["ci95_pp"];p=all_["paired_counts"].get(k)
        if p:
            fix,harm=p["fixed"],p["harmed"]
        else:
            patterns=[f"RL_{s}-parent" if k=="RL_mean-parent" else f"RL_{s}-CE_{s}" for s in SEEDS]
            fix,harm=[f"{np.mean([all_['paired_counts'][key][q] for key in patterns]):.2f}" for q in ("fixed","harmed")]
        lines.append(f"| {k} | {fix} | {harm} | {v['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    phrase=lambda flag:"达到" if flag else "未达到"
    lines += ["",f"同父策略的开发判据{phrase(c['shared_parent_dev_adjacent_criteria'])}。该判据要求父 Agent 超过同读出原图直答、三种子 RL 各自超过父 Agent，且两个相邻比较的配对区间下界都大于零。",
              "",f"RL 超过同输入监督的三种子逐一比较{phrase(c['rl_over_ce_all_seeds'])}，种子均值差的区间下界为 {comps['RL_mean-CE']['ci95_pp'][0]:+.2f} 个百分点。",
              "","三组回答头共用上游 SFT 和父 Agent；本轮数据为有历史暴露的开发来源。完整 SFT、Agent、RL 训练链的独立重复与新来源确认仍待验证。固定父 logits 的仅保留公开选项语义残差的对照及各题型纠错、致错和每种子区间见 metrics.json。"]
    return "\n".join(lines)+"\n"


def _bytes(path):
    return path.read_bytes()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("Refusing to replace different report: "+path.name)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        f.write(data);f.flush();os.fsync(f.fileno())
    try:
        if path.exists() and path.read_bytes()!=data:
            raise ValueError("Concurrent report differs: "+path.name)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def report(run, *, load_gold=None, expected_n=556):
    run=Path(run)
    binding_data=_bytes(run/"dev_binding.json")
    binding=json.loads(binding_data)
    preds_data=_bytes(run/"dev_predictions.json")
    heads_data=_bytes(run/"heads_freeze.json")
    if _sha(preds_data)!=binding["predictions_sha256"] or _sha(heads_data)!=binding["heads_sha256"]:
        raise ValueError("Frozen predictions or heads changed")
    rows=verify_predictions(json.loads(preds_data),expected_n)
    if load_gold is None:
        from eval_native_gain_gate import labels
        load_gold=labels
    gold=load_gold("dev",{r["id"]:r["n"] for r in rows})
    metrics=grade(rows,gold)
    metrics["evidence"]=dict(predictions_sha256=_sha(preds_data),heads_sha256=_sha(heads_data),
                             binding_sha256=_sha(binding_data),seeds=list(SEEDS),split="development")
    output=run/"delivery";output.mkdir(exist_ok=True)
    _write(output/"dev_questions.tsv",tsv(rows,gold).encode())
    _write(output/"metrics.json",(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
    _write(output/"README.md",markdown(metrics).encode())
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("run",type=Path)
    report(p.parse_args().run)
