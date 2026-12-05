"""Verify sealed full-size predictions and publish the Chinese GRPO report and training curves.

Run with the completed run directory. Reads seed traces, TSVs, resource and score
receipts, then writes the release under RUN/report.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from interactive_grpo_data import CHAINS,base,put
from interactive_grpo_credit import analyze
from interactive_grpo_cost import recount


def report(run):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    out=run/"report"
    out.mkdir(exist_ok=True)
    analyze(run,False)
    costs=recount(run)
    lines=["# 增强视觉 Agent 的两步 GRPO","",
           "本页汇总三个配对种子的官方原题正确率、同输入监督和路由贡献。每个种子遍历同一批 2247 道训练原题。",""]
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(8,6),layout="constrained")
    training=base.load(run/"training_freeze.json")["results"]
    for seed in CHAINS:
        groups=[]
        for batch in range(562):
            trace=base.load(run/str(seed)/"grpo/steps"/f"{batch:04}.json")["trace"]
            groups.append([np.mean([t[k] for t in trace]) for k in ("correct","moves")])
        n=np.arange(0,len(groups),32)
        avg=np.array([np.mean(groups[j:j+32],axis=0) for j in n])
        for i,ax in enumerate(axes):
            ax.plot(n+1,avg[:,i],label=str(seed),linewidth=1.3)
    axes[0].set_ylabel("Sample accuracy")
    axes[1].set_ylabel("Tool request fraction")
    axes[1].set_xlabel("Rollout batch (32-batch window)")
    axes[0].legend()
    fig.savefig(out/"curves.png",dpi=160)
    plt.close(fig)
    for split,n in (("dev",556),("test",1107)):
        folder=run/"eval"/split
        score=base.load(folder/"metrics.json")
        with (folder/"questions.tsv").open() as f:
            rows=list(csv.DictReader(f,delimiter="\t"))
        assert len(rows)==3*n
        methods=["SFT","Init","new_route","old_route","GRPO","CE","grpo_direct"]
        lines += ["## "+("历史开发集" if split=="dev" else "历史官方复评"),"",
                  "|种子|原图 SFT|增强 Agent|仅换请求|仅换回答|完整 GRPO|同输入监督|GRPO 强制直答|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        seed_counts=[]
        for seed in CHAINS:
            local=[r for r in rows if int(r["seed"])==seed]
            assert len({r["id"] for r in local})==n
            counts=[sum(r[m]==r["gold"] for r in local) for m in methods]
            assert all(v==score["seeds"][str(seed)]["counts"][k] for k,v in zip(methods,counts,strict=True))
            lines.append("|"+str(seed)+"|"+"|".join(str(v) for v in counts)+"|")
            seed_counts.append(counts)
        percentages=np.asarray(seed_counts)*100/n
        lines.append("|三种子均值（%）|"+"|".join(f"{v:.2f}" for v in percentages.mean(axis=0))+"|")
        lines.append("|种子范围（%）|"+"|".join(f"{min(v):.2f}–{max(v):.2f}" for v in percentages.T)+"|")
        lines+=["","每行分母为 "+str(n)+"。按来源配对重抽样 2000 次，各种子对同一题的差先取平均。",""]
        lines+=["三个种子强制原图直答的正确题数如下。",""]
        for method, label in (("init_direct","增强 Agent"),("grpo_direct","GRPO"),("ce_direct","同输入监督")):
            direct=[score["seeds"][str(s)]["counts"][method] for s in CHAINS]
            lines.append(f"- {label} 为 "+ "、".join(map(str,direct)) + "。")
        lines.append("")
        for key in ("GRPO-Init","GRPO-CE","GRPO-old_route","new_route-Init"):
            d=score["deltas"][key]
            net=[score["seeds"][str(s)]["differences"][key]["net"] for s in CHAINS]
            low,high=d["ci95_pp"]
            lines.append(f"- {key} 平均 {d['delta_pp']:+.3f} 个百分点，95% 区间 [{low:+.3f}, {high:+.3f}]，逐种子净正确差 {net}。")
        lines+=["",f"改变调用的去重题数为 {score['unique_route_changes']}。逐题表和分项在 [questions.tsv](../eval/{split}/questions.tsv) 与 [metrics.json](../eval/{split}/metrics.json)。",""]
    endpoint=score["deltas"]
    system=endpoint["GRPO-Init"]["delta_pp"]
    route=endpoint["GRPO-old_route"]["delta_pp"]
    ce=endpoint["GRPO-CE"]["delta_pp"]
    per_seed=[score["seeds"][str(s)]["differences"]["GRPO-Init"]["net"] for s in CHAINS]
    stable=all(x>0 for x in per_seed) and endpoint["GRPO-Init"]["ci95_pp"][0]>0
    signal="观察到平均增益" if system>0 else ("平均持平" if system==0 else "平均正确率下降")
    routing="新调用决策带来净纠错" if route>0 else ("两套路由净正确数相同" if route==0 else "新调用决策的致错多于纠错")
    lines+=["## 官方复评判定","",f"与增强 Agent 比较，{signal}。三个种子中 {sum(x>0 for x in per_seed)} 个净增为正。"
            +("达到预设的跨种子稳定条件。" if stable else "当前结果未达到预设的跨种子稳定条件。")
            +f"固定训练后的回答器，{routing}。",""]
    lines+=["## 结论与成本","",
            f"相对增强 Agent 的平均准确率变化为 {system:+.3f} 个百分点。固定 GRPO 回答器，仅采用新请求策略的变化为 {route:+.3f} 个百分点。相对同输入继续监督变化为 {ce:+.3f} 个百分点。三项分别衡量系统、路由及训练目标的增量。历史官方题已有暴露。",
            "", "本次复用真实工具观察，新第三方 API 请求数为 0。每个种子各训练 17,976 条 GRPO 轨迹和匹配视图的监督对照。下列时间为训练循环，模型加载、参考打分和终评另计。",""]
    for seed in CHAINS:
        arms=training[str(seed)]["arms"]
        grpo,ce=[costs["seeds"][str(seed)][a] for a in ("grpo","ce")]
        lines.append(f"- {seed} 的 GRPO / CE 分别为 {arms['grpo']['seconds']/3600:.2f} / {arms['ce']['seconds']/3600:.2f} GPU 小时，"
                     f"完成 {grpo['forwards']:,} / {ce['forwards']:,} 次模型前向，读取 {grpo['input_tokens']:,} / {ce['input_tokens']:,} 个模型输入 token（含视觉位置）。")
    lines += ["",f"共享训练参考分布使用 {costs['reference']['forwards']:,} 次前向。训练前向按实际路径、采样及优化器遍数复算，排除反向传播内部重计算。输入长度按原处理器、图像裁剪和提示逐项重算。",""]
    for split,label in (("dev","开发"),("test","官方复评")):
        ev=costs["evaluation"][split]
        total=ev["all_models"]
        lines.append(f"- {label}各策略合计请求过 {ev['requested_union']} 道不同题，其中 {ev['available_union']} 道有标准标记。"
                     f"{ev['models']} 份语言权重共完成 {total['forwards']:,} 次前向，消耗 {total['input_tokens']:,} 个输入 token。")
    lines+=["","各策略逻辑请求见逐题记录。缓存标记图的模型读取次数、优化器和采样开销见[成本复算](../cost/full.json)。"]
    lines+=["","[训练曲线](curves.png) · [训练审计](../training_freeze.json) · [采样重放覆盖](../sampling_replay/full.json) · [动作与终答信用分配](../credit/full/summary.json) · [评价冻结](../eval_lock.json)"]
    (out/"README.md").write_text("\n".join(lines)+"\n")
    put(out/"verification.json",dict(predictions_recounted=3*(556+1107),report=base.sha(out/"README.md"),
        curves=base.sha(out/"curves.png"),training=base.sha(run/"training_freeze.json"),
        costs=base.sha(run/"cost/full.json")))


if __name__=="__main__":
    report(Path(sys.argv[1]))
