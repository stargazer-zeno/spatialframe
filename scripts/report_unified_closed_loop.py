"""Audit real training paths, count official predictions independently and publish an inspectable comparison.

Usage: report_unified_closed_loop.py RUN OUTPUT. Requires the completed sealed endpoint
and full development predictions. Compact raw outputs and NAS weight identities accompany the report.
"""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import shutil

import numpy as np
from unified_closed_loop_eval import (BASE,DATA,FIRST_SEED,HIST,PREVIOUS,UNWEIGHTED,atom,check_freeze,
    keyed,models,prediction,prepared,read,read_jsonl,sha256)
from unified_closed_loop_train import SUPERVISION


def load_gz(p):
    with gzip.open(p,"rt") as f:return [json.loads(line) for line in f]


def compact(path, rows):
    blob=b"".join((json.dumps(r,ensure_ascii=False)+"\n").encode() for r in rows)
    path.write_bytes(gzip.compress(blob,mtime=0))


def intervals(rows,diff):
    by=defaultdict(list)
    for r in rows:by[r["source"]].append(diff(r))
    values=np.array([sum(v) for v in by.values()])
    sizes=np.array([len(v) for v in by.values()])
    idx=np.random.default_rng(20260920).integers(0,len(by),size=(2000,len(by)))
    boots=100*values[idx].sum(axis=1)/sizes[idx].sum(axis=1)
    return dict(delta_pp=float(100*values.sum()/sizes.sum()),ci95_pp=np.quantile(boots,[.025,.975]).tolist())


def original_sft_evidence():
    """Replay the published base and raw-SFT development submissions without model inference."""
    protocol=read(BASE/"protocol.json")
    published=read(BASE/"paired.json")
    for name in ("val_inputs.jsonl","val_gold.jsonl"):
        assert sha256(DATA/name)==protocol["evaluation"][name]
    assert protocol["adapter"]["weights_sha256"]==read(PREVIOUS/"protocol.json")["init"]
    gold=keyed(read_jsonl(DATA/"val_gold.jsonl"))
    correct={}
    for name in ("base","sft"):
        path=BASE/(name+".jsonl")
        assert sha256(path)==published["hashes"][path.name]
        responses=keyed(read_jsonl(path))
        assert responses.keys()==gold.keys()
        correct[name]={}
        for k,r in responses.items():
            assert r["shift"]==0 and r["prediction"]==prediction(r["logits"])
            correct[name][k]=r["prediction"]==gold[k]["answer"]
    counts=dict(total=len(gold),base=sum(correct["base"].values()),sft=sum(correct["sft"].values()),
                fixed=sum(correct["sft"][k] and not correct["base"][k] for k in gold),
                broken=sum(correct["base"][k] and not correct["sft"][k] for k in gold))
    assert counts==published["counts"]["all"]
    return dict(counts=counts,source=str(BASE),inputs_sha256=protocol["evaluation"]["val_inputs.jsonl"],
                weights_sha256=protocol["adapter"]["weights_sha256"],paired_sha256=sha256(BASE/"paired.json"))


def replay_rollouts(steps,seed):
    """Replay the CPU categorical sampler from logged policy scores and the actual per-view exposure."""
    import torch
    rng=torch.Generator(device="cpu").manual_seed(seed)
    def draw(values,n):
        prob=torch.tensor(values,dtype=torch.float32).exp()
        return torch.multinomial(prob,n,replacement=True,generator=rng).tolist()
    counts=Counter()
    for step in steps:
        counts["updates_with_reward_variation"]+=int(any(r["std"]>0 for r in step["rows"]))
        for r in step["rows"]:
            moves=r["moves"]
            sampled=draw(r["route_logp"],len(moves))
            counts["route_draws"]+=len(moves)
            counts["route_draw_matches"]+=sum(a==b for a,b in zip(moves,sampled,strict=True))
            # Follow the recorded view on each trajectory, including original-image fallbacks.
            views=[int(bool(m and r["available"])) for m in moves]
            for v in sorted(set(views)):
                idx=[i for i,actual in enumerate(views) if actual==v]
                sampled=draw(r["answer_logp"][str(v)],len(idx))
                counts["answer_draws"]+=len(idx)
                counts["answer_draw_matches"]+=sum(a==r["picks"][i] for a,i in zip(sampled,idx,strict=True))
    return dict(counts)


def audit_training(run,out,seeds):
    gold=keyed(read_jsonl(SUPERVISION/"train_gold.jsonl"))
    cfg=prepared(run)
    training={}
    hard=keyed([dict(id=r["input"]["id"],**r) for r in read_jsonl(run/"hard.jsonl")])
    original=read_jsonl(PREVIOUS/"train.jsonl")
    for name in models(seeds)[1:]:
        parent=run/name
        info=read(parent/"result.json")
        assert info["parent"]==(read(PREVIOUS/"protocol.json")["init"] if name=="balanced" else training["balanced"]["sha"])
        assert sha256(parent/"adapter/adapter_model.safetensors")==info["sha"] and info["change"]>0
        logs=[read(p) for p in sorted((parent/"steps").glob("*.json"))]
        assert [r["step"] for r in logs]==list(range(1,info["steps"]+1))
        assert all(np.isfinite(s["norm"]) and s["lr"]>0 for s in logs)
        rows=[r for s in logs for r in s["rows"]]
        assert len(rows)==info["examples"]==len(set(r["id"] for r in rows))
        cost=Counter()
        if name=="balanced":
            assert len(logs)==231 and len(rows)==1842
            assert [r["id"] for r in rows]==[r["target"]["id"] for r in original]
            assert all(r["answer"]==gold[r["id"]]["answer"] and r["action"]==int(x["target"]["action"]=="tool") and
                r["mask"]==x["target"].get("mask_action",False) for r,x in zip(rows,original))
            cost.update(answer_labels=1842,action_labels=sum(not r["mask"] for r in rows),
                        answer_state_forwards=len(rows),route_state_forwards=sum(not r["mask"] for r in rows))
        else:
            import random
            order=sorted(hard)
            random.Random(info["seed"]).shuffle(order)
            assert [r["id"] for r in rows]==order and len(rows)==725 and len(logs)==182
            if info["arm"]=="ce":mate=load_gz(out/(f"rl_{info['seed']}_train.jsonl.gz"))
            for i,r in enumerate(rows):
                k=r["id"]
                y="ABCD".index(gold[k]["answer"])
                assert y==r["target"] and len(r["moves"])==cfg["draws"] and set(r["moves"]).issubset({0,1})
                assert r["available"]==bool(hard[k]["input"]["observation"])
                assert set(r["answer_logp"])=={str(int(bool(m and r["available"]))) for m in r["moves"]}
                assert all(abs(np.exp(lp).sum()-1)<1e-5 for lp in [r["route_logp"],*r["answer_logp"].values()])
                cost.update(route_draws=len(r["moves"]),tool_requests=sum(r["moves"]),usable_draws=sum(r["moves"])*int(r["available"]),
                            route_state_forwards=1,answer_state_forwards=len(r["answer_logp"]))
                if info["arm"]=="rl":
                    expected=[int(a==y) for a in r["picks"]]
                    assert len(expected)==cfg["draws"] and r["rewards"]==expected
                    std=np.std(expected,ddof=1)
                    assert abs(std-r["std"])<1e-6 and np.allclose(r["advantages"],(expected-np.mean(expected))/(std+1e-4),atol=1e-5)
                    cost.update(reward_sum=sum(expected),mixed_reward_groups=int(std>0),mixed_action_groups=int(len(set(r["moves"]))>1))
                else:
                    cost.update(action_labels=int(r["supervised_action"] is not None),answer_labels=len(r["answer_logp"]),
                                answer_ce_exposures=len(r["moves"]))
                    other=mate[i]
                    assert r["id"]==other["id"] and r["moves"]==other["moves"] and r["supervised_action"]==hard[k]["action"]
        compact(out/(name+"_train.jsonl.gz"),rows)
        compact(out/(name+"_updates.jsonl.gz"),[{k:v for k,v in r.items() if k!="rows"} for r in logs])
        training[name]=dict(info,cost=cost,weights=str(parent/"adapter"),resume_sha=sha256(parent/"resume.pt"),
                            model_and_shuffle_seed=cfg["balanced_seed"] if name=="balanced" else info["seed"])
        if name!="balanced":
            training[name]["mean_conditional_kl"]=float(np.mean([r["kl"] for r in rows]))
        if info["arm"]=="rl":
            training[name]["sampling_replay"]=replay_rollouts(logs,info["seed"])
    return training


def compare(run,out,split,seeds):
    names=models(seeds)
    truth=keyed(read_jsonl(DATA/(split+"_gold.jsonl")))
    sources=keyed([r for r in read_jsonl(DATA/"sources.jsonl") if r["split"]==split])
    if split=="test":
        historic=read(HIST/"audit.json")
        p=Path(historic["run"])/"raw.jsonl"
        assert sha256(p)==historic["raw_sha256"]["raw"]
    else:
        p=BASE/"sft.jsonl"
        assert sha256(p)==read(BASE/"paired.json")["hashes"][p.name]
    raw=read_jsonl(p)
    predictions={"base":{(r["id"],r["shift"]):r for r in raw}}
    for r in raw:assert r["prediction"]==prediction(r["logits"])
    maps={}
    for n in names:
        if n==UNWEIGHTED and split=="val":
            old=PREVIOUS/"route.jsonl"
            assert sha256(old)==read(Path("reports/unified_native_agent_sft_v1/metrics.json"))["hashes"]["route.jsonl"]
            rr=[dict(r,shift=0,route=r["action_logits"],auto=r["direct"],available=False) for r in read_jsonl(old)]
            assert not any(r["request"] for r in rr)
        else:
            path=run/split/n/"responses.jsonl.gz"
            assert sha256(path)==read(run/split/n/"metrics.json")["raw"]
            rr=load_gz(path)
            shutil.copyfile(path,out/(split+"_"+n+".jsonl.gz"))
        maps[n]={(r["id"],r["shift"]):r for r in rr}
        assert len(maps[n])==len(rr)==len(raw) and maps[n].keys()==predictions["base"].keys()
    paired=[]
    for k,g in truth.items():
        nopts=g["n"];y="ABCD".index(g["answer"])
        shifts=range(nopts if split=="test" else 1)
        ok={}
        def outcomes(letters):
            flags=[(i+"ABCD".index(a))%nopts==y for i,a in enumerate(letters)]
            return [int(flags[0]),int(all(flags))]
        ok["raw_sft"]=outcomes([predictions["base"][k,s]["prediction"] for s in shifts])
        actions={}
        for name,db in maps.items():
            for mode in ("auto","direct"):
                ok[name+"_"+mode]=outcomes([prediction(db[k,s][mode]) for s in shifts])
            for s in shifts:
                e=db[k,s]
                assert e["request"]==(prediction(e["route"])=="B") and (e["available"] or e["auto"]==e["direct"])
            actions[name]=[dict(request=bool(db[k,s]["request"]),use=bool(db[k,s]["available"])) for s in shifts]
        paired.append(dict(id=k,family=g["family"],source=sources[k]["source_group"],ok=ok,actions=actions))
    assert len(paired)==(1107 if split=="test" else 556)
    metrics={}
    for mode in paired[0]["ok"]:
        by={}
        for fam in ("all","human2","animal","animal2","animal4"):
            sub=[r for r in paired if fam=="all" or r["family"]==fam or (fam=="animal" and r["family"].startswith("animal"))]
            by[fam]=dict(total=len(sub),original=sum(r["ok"][mode][0] for r in sub))
            if split=="test":by[fam]["circular"]=sum(r["ok"][mode][1] for r in sub)
        metrics[mode]=by
    comparisons={}
    for name in names:
        group=[r for r in paired]
        a=name+"_auto";d=name+"_direct"
        cost=dict(request=sum(r["actions"][name][0]["request"] for r in group),used=sum(r["actions"][name][0]["use"] for r in group),
            all_order_requests=sum(sum(s["request"] for s in r["actions"][name]) for r in group),
            fixed=sum(r["ok"][a][0]>r["ok"][d][0] for r in group),broken=sum(r["ok"][a][0]<r["ok"][d][0] for r in group))
        metrics[a]["actions"]=cost
        metrics[a]["fallback_reasons"]=dict(Counter(str(r.get("failure") or "unspecified") for r in maps[name].values()
                                                    if r["shift"]==0 and r["request"] and not r["available"]))
        for target in (d,"raw_sft"):
            comparisons[a+" minus "+target]=intervals(group,lambda r:r["ok"][a][0]-r["ok"][target][0])
        if name!=UNWEIGHTED or split!="val":
            for mode in ("auto","direct"):
                scored=read(run/split/name/"metrics.json")["scores"][mode]
                for metric,s in scored.items():
                    assert s["correct"]==metrics[name+"_"+mode]["all"][metric] and s["total"]==len(group)
    for target in ("raw_sft","balanced_auto","ce","self_direct"):
        def delta(row,j):
            values=[]
            for s in seeds:
                t=f"ce_{s}_auto" if target=="ce" else f"rl_{s}_direct" if target=="self_direct" else target
                values.append(row["ok"][f"rl_{s}_auto"][j]-row["ok"][t][j])
            return float(np.mean(values))
        for j,stat in enumerate(["original","circular"] if split=="test" else ["original"]):
            comparisons["RL mean minus "+target+" "+stat]=intervals(paired,lambda r:delta(r,j))
    with (out/(split+"_questions.tsv")).open("w",newline="") as stream:
        writer=csv.writer(stream,delimiter="\t",lineterminator="\n")
        writer.writerow(["id","family","official_answer","raw_sft",*[n+"_"+f for n in names for f in ("direct","autonomous","requested","used")]])
        for item in paired:
            k=item["id"]
            fields=[k,item["family"],truth[k]["answer"],predictions["base"][k,0]["prediction"]]
            for name in names:
                e=maps[name][k,0]
                fields.extend([prediction(e["direct"]),prediction(e["auto"]),int(e["request"]),int(e["available"])])
            writer.writerow(fields)
    compact(out/(split+"_paired.jsonl.gz"),paired)
    return dict(scores=metrics,comparisons=comparisons)


def report(run,out):
    f=check_freeze(run)
    seeds=f["seeds"]
    out.mkdir(parents=True,exist_ok=True)
    base=original_sft_evidence()
    train=audit_training(run,out,seeds)
    data={s:compare(run,out,s,seeds) for s in ("val","test")}
    for name in ("protocol.json","endpoint_freeze.json","dev_decision.json"):
        shutil.copyfile(run/name,out/name)
    costs=Counter()
    for p in (run/"test/tools/items").glob("*/*_attempts/*.json"):
        r=read(p);u=(r.get("raw") or {}).get("usage") or {}
        costs.update(attempts=1,tokens=u.get("total_tokens") or 0)
    costs["statuses"]=dict(Counter(read(p)["status"] for p in (run/"test/tools/items").glob("*/*_attempts/*.json")))
    costs["physical_items"]=len(read_jsonl(run/"test/tools/packet.jsonl"))
    atom(out/"audit.json",dict(run=str(run),initial_sft_development=base,training=train,results=data,official_tool_cost=costs,model_readout="argmax over valid letters; raw and requested pixels only",
         training_protocol_sha=sha256(run/"protocol.json"),reference_logits_sha=sha256(run/"references.json")))
    lines=["# 统一视觉 Agent 训练与官方原题复评",
        "本报告用于核查配平 SFT、交互 RL 及同输入追加监督。人物与动物共享模型，按官方原题计分。"]
    prev=base["counts"]
    lines.append(f"原图 SFT 阶段复用已发布的同题原始回答。开发集基座答对 {prev['base']}/{prev['total']}，原图 SFT 答对 {prev['sft']}/{prev['total']}，纠错 {prev['fixed']} 道、致错 {prev['broken']} 道。后续各阶段从该 SFT 权重出发。")
    for split,title in (("val","开发集"),("test","官方测试集复评")):
        scores=data[split]["scores"]
        table=["| 方法 | 正确／题数 | 人物正确 | 动物二选一 | 动物四选一 | 自主请求／可用 | 相对同权重直答纠错／致错 | 循环全对 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for n in ["raw_sft",*[m+"_auto" for m in models(seeds)]]:
            r=scores[n];a=r.get("actions",{})
            table.append(f"| {n} | {r['all']['original']}/{r['all']['total']} | {r['human2']['original']} | {r['animal2']['original']} | {r['animal4']['original']} | {a.get('request',0)}/{a.get('used',0)} | {a.get('fixed',0)}/{a.get('broken',0)} | {r['all'].get('circular','—')} |")
        lines.extend(["## "+title,"\n".join(table)])
    for target,label in (("raw_sft","原图 SFT"),("self_direct","RL 同权重直答"),("balanced_auto","配平 Agent 起点"),("ce","匹配监督")):
        c=data["test"]["comparisons"]["RL mean minus "+target+" original"]
        lo,hi=c["ci95_pp"]
        lines.append(f"官方复评中，RL 自主策略相对{label}的差值为 {c['delta_pp']:+.2f} 个百分点，来源组配对 95% 区间为 [{lo:+.2f}, {hi:+.2f}]。")
    cost_table=["| 训练臂 | 更新数 | 路线／回答状态前向数 | 正式训练循环分钟 | 峰值已分配 GiB |",
                "|---|---:|---:|---:|---:|"]
    for name,meta in train.items():
        costs_arm=meta["cost"]
        cost_table.append(f"| {name} | {meta['steps']} | {costs_arm['route_state_forwards']}/{costs_arm['answer_state_forwards']} | {meta['session_seconds']/60:.1f} | {meta['peak_bytes']/2**30:.2f} |")
    lines.extend(["## 训练成本","\n".join(cost_table),
                  "前向数按用于决策的状态计，每个状态可产出多次动作样本；梯度检查点的内部重算另计。时间为保存元数据中的本次训练循环用时，模型加载、参考分数计算与终评另行发生。追加监督在每个实际出现的回答视图上以正确选项训练，按对应 RL 视图的出现次数加权。"])
    for seed in seeds:
        replay=train[f"rl_{seed}"]["sampling_replay"]
        lines.append(f"RL 种子 {seed} 的 182 次更新中，{replay['updates_with_reward_variation']} 次至少有一道题产生不同正确性奖励。由种子与记录的策略概率重放，路线抽样一致 {replay['route_draw_matches']}/{replay['route_draws']}，按实际观察重放的答案抽样一致 {replay['answer_draw_matches']}/{replay['answer_draws']}。")
    lines.append(f"实际训练种子为 {seeds}。每臂每种子使用 725 道训练难题、182 次更新。终评中工具按请求运行并跨权重及选项顺序共享相同问题的观察，物理队列 {costs['physical_items']} 道，API 尝试 {costs['attempts']} 次，已返回用量 {costs['tokens']} tokens。可用观察与系统调用分别计数。")
    lines.append("本次官方测试题此前已评估，结果属于冻结方法复评；示范和视觉审核保留机器来源。按题型、换序、同权重直答、逐题修正与损害详见 audit.json；可在电子表格中打开 val_questions.tsv 和 test_questions.tsv 检查每一道原题。")
    (out/"README.md").write_text("\n\n".join(lines)+"\n")
    files={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="files.json"}
    atom(out/"files.json",files)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    a=parser.parse_args();report(a.run.resolve(),a.out)
