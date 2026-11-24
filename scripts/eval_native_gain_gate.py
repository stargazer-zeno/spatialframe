"""Fit and evaluate a selective visual-tool policy from the frozen native SFT scores.

Run with RUN and pilot, fit, or dev. Pilot uses only original-order training scores.
Fit writes source-held-out training predictions and freezes the full-training policy.
Dev reloads the frozen policy, writes predictions without reading labels, then grades
all 556 development questions. The training and development denominators stay intact.
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from mirrorframe import native_gain_gate as gate
from mirrorframe.pipeline_full import atom, exclusive
import score_native_gain_gate as scorer


SEED = 20260920
TRAIN = Path("data/annotations/native_final_review_v2")
DEV = Path("data/annotations/native_official_v3")
METHODS = ("single", "direct", "forced", "agent")


def load(path):
    return json.loads(path.read_bytes())


def immutable(path, obj):
    if path.exists():
        if load(path) != json.loads(json.dumps(obj, allow_nan=False)):
            raise ValueError(f"Existing record differs: {path}")
    else:
        atom(path, obj)


def code_identity():
    return {Path(p).name: scorer.sha(p) for p in (__file__, gate.__file__, scorer.__file__)}


@dataclass
class Question:
    key: str
    group: str
    direct: gate.View
    marked: object
    raw_choice: int
    marked_choice: int
    single: int
    choices: int
    orders: int


def read_inputs(run, split, pilot=False):
    """Bind every counterfactual view to the root scoring protocol; read no answers."""
    protocol = scorer.sha(run / "protocol.json")
    manifest = run / (split + "_input.json")
    checks = load(run / "protocol.json")
    if scorer.sha(manifest) != checks["source_sha"][split]:
        raise ValueError("Input manifest changed")
    items = []
    combined = hashlib.sha256()
    for row in load(manifest):
        if pilot:
            if split != "train":
                raise ValueError("Original-order pilot is training only")
            raw, marked = [row["direct0"]], [row["marked0"]]
        else:
            record = load(run / "scores" / split / (row["id"] + ".json"))
            scorer.check_saved(row, record, protocol)
            if record["available"] != bool(row["observation"]):
                raise ValueError("Observed availability changed")
            combined.update((row["id"] + record["rotations_sha256"] + "\n").encode())
            raw = [r["direct"] for r in record["rotations"]]
            marked = [r["marked"] for r in record["rotations"]]
        direct = gate.rotations(raw)
        other = gate.rotations(marked) if row["observation"] else None
        texts = [re.sub(r"^\s*[A-D][.\):]\s*", "", text).strip().casefold() for text in row["options"]]
        rc = gate.public_raw_choice(direct, texts)
        mc = gate.public_raw_choice(other, texts) if other is not None else rc
        items.append(Question(row["id"], row["source_group"], direct, other, rc, mc,
                              int(np.argmax(raw[0])), len(texts), len(raw)))
    if len(items) != scorer.N[split] or len(set(x.key for x in items)) != len(items):
        raise ValueError("Question denominator mismatch")
    return items, combined.hexdigest() if not pilot else scorer.sha(manifest)


def labels(split, option_counts):
    manifest = load(TRAIN / "manifest.json")
    if split == "train":
        path = TRAIN / "train_gold.jsonl"
        expected = manifest["outputs"][path.name]
    elif split == "dev":
        path = DEV / "val_gold.jsonl"
        expected = manifest["evaluation"][path.name]
    else:
        raise ValueError("Unsupported split")
    if scorer.sha(path) != expected:
        raise ValueError("Wrong supervision")
    gold = scorer.by_id(scorer.stream(path))
    if set(gold) != set(option_counts):
        raise ValueError("Scoring identities differ")
    for key, count in option_counts.items():
        if gold[key]["n"] != count or gold[key]["answer"] not in tuple("ABCD"[:count]):
            raise ValueError("Invalid answer mapping")
    return gold


def train_policy(questions, gold):
    return gate.fit([q.direct for q in questions], [q.marked for q in questions],
                    ["ABCD".index(gold[q.key]["answer"]) for q in questions], [q.group for q in questions])


def deploy(q, policy):
    calls = []

    def fetch():
        calls.append(q.key)
        return q.marked

    decision = gate.predict_one(policy, q.direct, fetch, raw_choice=q.raw_choice)
    if len(calls) != int(decision.request):
        raise ValueError("Visual tool execution inconsistent with action")
    if not decision.available and decision.pred != q.raw_choice:
        raise ValueError("Invalid fallback")
    return dict(id=q.key, source_group=q.group, n=q.choices, orders=q.orders, single=q.single, direct=q.raw_choice,
                forced=q.marked_choice, agent=decision.pred, request=decision.request,
                available=decision.available, accepted=decision.accepted, pre_p=decision.pre_p, post_p=decision.post_p)


def contrasts(rows):
    n = len(rows)
    out = {"n":n, "sources":len({r["source_group"] for r in rows})}
    out.update({method:sum(r[method] == r["gold"] for r in rows) for method in METHODS})
    out.update({k:sum(r[k] for r in rows) for k in ("request", "available", "accepted")})
    out["fixed"] = sum(r["agent"] == r["gold"] != r["direct"] for r in rows)
    out["harmed"] = sum(r["agent"] != r["gold"] == r["direct"] for r in rows)
    if out["agent"] - out["direct"] != out["fixed"] - out["harmed"]:
        raise ValueError("Invalid paired counts")
    out["direct_forwards_deploy"] = sum(r["orders"] for r in rows)
    out["extra_marked_forwards_deploy"] = sum(r["orders"] for r in rows if r["available"])
    return out


def intervals(rows):
    groups = sorted(set(r["source_group"] for r in rows))
    index = {g:i for i,g in enumerate(groups)}
    comparisons = (("agent", "direct"), ("agent", "single"), ("direct", "single"), ("forced", "direct"))
    by_group = np.zeros((len(groups), 1+len(comparisons)), dtype=int)
    for r in rows:
        cell = by_group[index[r["source_group"]]]
        cell[0] += 1
        for j,(a,b) in enumerate(comparisons, 1):
            cell[j] += int(r[a] == r["gold"]) - int(r[b] == r["gold"])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(20):
        sample = rng.integers(0, len(groups), size=(100,len(groups)))
        summed = by_group[sample].sum(axis=1)
        boot.append(100*summed[:,1:]/summed[:,:1])
    bands = np.quantile(np.concatenate(boot), [0.025,0.975], axis=0)
    return {f"{a}-{b}":{"pp":float(100*by_group[:,j+1].sum()/len(rows)),
                          "ci95_pp":bands[:,j].tolist()} for j,(a,b) in enumerate(comparisons)}


def grade(preds, gold):
    rows = [dict(p, gold="ABCD".index(gold[p["id"]]["answer"]), family=gold[p["id"]]["family"]) for p in preds]
    folds = sorted({r["fold"] for r in rows if "fold" in r})
    return dict(overall=contrasts(rows), by_family={f:contrasts([r for r in rows if r["family"]==f])
                for f in sorted({r["family"] for r in rows})},
                by_fold={str(f):contrasts([r for r in rows if r["fold"]==f]) for f in folds},
                paired=intervals(rows))


def train(run, pilot):
    qs, scores_sha = read_inputs(run, "train", pilot)
    gold = labels("train", {q.key:q.choices for q in qs})
    name = "pilot" if pilot else "fit"
    dest = run / "gate" / name
    preds = []
    seen = set()
    groups = [q.group for q in qs]
    for i,(tr,held) in enumerate(gate.group_folds(groups, SEED)):
        if {groups[j] for j in tr} & {groups[j] for j in held}:
            raise ValueError("Source contamination in outer folds")
        model = train_policy([qs[j] for j in tr], gold)
        for j in held:
            if j in seen:
                raise ValueError("Repeated outer prediction")
            seen.add(j)
            preds.append(dict(deploy(qs[j], model), fold=i))
    if len(seen) != len(qs):
        raise ValueError("Incomplete cross-fit")
    preds.sort(key=lambda x:x["id"])
    immutable(dest/"oof_predictions.json", preds)
    immutable(dest/"summary.json", grade(preds,gold))
    model = train_policy(qs, gold)
    archive = dict(model=model.to_dict(), code=code_identity(), score_protocol=scorer.sha(run/"protocol.json"),
                   train_scores=scores_sha, train_gold=load(TRAIN/"manifest.json")["outputs"]["train_gold.jsonl"],
                   oof_predictions=scorer.sha(dest/"oof_predictions.json"))
    immutable(dest/"policy.json", archive)
    return load(dest/"summary.json")["overall"]


def evaluate(run):
    frozen = run/"gate/fit/policy.json"
    archive = load(frozen)
    if archive["code"] != code_identity() or archive["score_protocol"] != scorer.sha(run/"protocol.json"):
        raise ValueError("Frozen training policy/source mismatch")
    model = gate.Policy.from_dict(archive["model"])
    qs, scores_sha = read_inputs(run, "dev")
    dest=run/"gate/dev"
    preds = [deploy(q,model) for q in qs]
    immutable(dest/"predictions.json",preds)
    immutable(dest/"binding.json",dict(frozen_policy=scorer.sha(frozen),dev_scores=scores_sha,
              predictions=scorer.sha(dest/"predictions.json"),code=code_identity()))
    gold=labels("dev",{q.key:q.choices for q in qs})
    summary=grade(load(dest/"predictions.json"),gold)
    immutable(dest/"summary.json",summary)
    return summary["overall"]


def report(run):
    folder=run/"delivery"
    folder.mkdir(exist_ok=True)
    scores={name:load(run/"gate"/name/"summary.json") for name in ("pilot","fit","dev")}
    lines=["# 原题视觉工具的增量收益", "用于核查真实工具观察与同权重原图直答的差异。主比较使用相同的循环选项读出，额外的定位、标记与回答前向单独计数。",
           "| 数据 | 题数 | 单顺序 SFT | 同读出原图 | 强制工具 | Agent | 请求／可用／改答 | 纠正／致错 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key,label in (("pilot","单顺序训练外折"),("fit","全换序训练外折"),("dev","全换序开发")):
        a=scores[key]["overall"]
        lines.append(f"| {label} | {a['n']} | {a['single']} | {a['direct']} | {a['forced']} | {a['agent']} | {a['request']}/{a['available']}/{a['accepted']} | {a['fixed']}/{a['harmed']} |")
    gap=scores["dev"]["paired"]["agent-direct"]
    a=scores["dev"]["overall"]
    lines.extend(["",f"556 道开发题的工具增量为 {a['fixed']-a['harmed']:+d} 题，{gap['pp']:+.2f} 个百分点，按来源组配对的 95% 区间为 [{gap['ci95_pp'][0]:+.2f}, {gap['ci95_pp'][1]:+.2f}]。部署时相同读出的原图前向数为 {a['direct_forwards_deploy']}，工具成功后增加 {a['extra_marked_forwards_deploy']} 次标记前向。", "",
                  "三个分组使用一套调用与接受规则。开发预测在读取金标前保存；两条潜在路径使用真实模型概率与已有的 Gemini 观察重放。训练外折只留出门控训练数据，基础 SFT 已见过这批训练原题。既有开发集有历史暴露。本阶段没有读取官方测试题。"])
    (folder/"README.md").write_text("\n".join([lines[0],"",*lines[1:2],"",*lines[2:]])+"\n")
    pred=load(run/"gate/dev/predictions.json")
    gold=labels("dev",{p["id"]:p["n"] for p in pred})
    with (folder/"dev_questions.tsv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["id","source_group","family","gold",*METHODS,"request","available","accepted"],delimiter="\t",lineterminator="\n")
        writer.writeheader()
        for p in pred:
            g=gold[p["id"]]
            writer.writerow(dict(id=p["id"],source_group=p["source_group"],family=g["family"],gold=g["answer"],
                            **{m:"ABCD"[p[m]] for m in METHODS},**{k:int(p[k]) for k in ("request","available","accepted")}))
    immutable(folder/"metrics.json",scores)
    immutable(folder/"policy.json",load(run/"gate/fit/policy.json"))
    immutable(folder/"evidence.json",dict(run=str(run),score_protocol=scorer.sha(run/"protocol.json"),
              development=load(run/"gate/dev/binding.json"),raw_tsv=scorer.sha(folder/"dev_questions.tsv"),
              fit_predictions=scorer.sha(run/"gate/fit/oof_predictions.json"),code=code_identity()))
    return a


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("stage",choices=["pilot","fit","dev","report"])
    args=parser.parse_args()
    run=args.run.resolve()
    with exclusive(run):
        if args.stage=="report":
            outcome=report(run)
        elif args.stage=="dev":
            outcome=evaluate(run)
        else:
            outcome=train(run,args.stage=="pilot")
    print(json.dumps(outcome,ensure_ascii=False))
