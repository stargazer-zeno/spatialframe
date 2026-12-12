# AG-Agent 复现附录

本附录用于从 Git 中已封存的回执和汇总重建正文五张表与图 2，并定位逐题统计。基准快照为 `bb1e354fa8843e71c691602ca72342d3d3076e20`。原计划第 4 节的图表编号沿用于正文，其版本指纹见 [P0 来源记录](../paper_p0_readiness/source_freeze.json)。

## 数据范围与统计单位

| 数据 | 分母 | 用途 |
|---|---:|---|
| 冻结训练 | 2,247 题，2,246 个来源组 | 三个 SFT 种子。P2 和 P3a 的选择使用按来源留出的 5 折 |
| 官方开发 | 556 题，553 个来源组 | 冻结链路的比较和工具故障干预 |
| 官方历史测试 | 1,107 题，1,099 个来源组 | 历史复评，曾有开发暴露 |
| P5 | 312 对，233 个元数据来源组 | 身体题、画面题各 312 道。同图全对率以 312 对为分母 |
| P6c | 预选的 100 道开发题 | 每题 × 3 种子 × 3 策略，900 次计时。各策略比较共享相同的 300 个题目与种子组合 |

训练协议和评测中使用的三个上游种子为 20261125、20261126、20261127。早期 GRPO 对照按其独立运行编号 20261205、20261206、20261207 展示。一个种子内先按整个划分判分，正文呈现各种子准确率的平均。新数据的同图两题均对要求两个答案均与参考标签一致。均值保留两位小数，增量用未舍入数值计算。来源配对自助法在每次抽样时共同重抽各臂和种子，重复 2,000 次，随机种子 20260920。

## 从数字定位回执

| 正文位置 | 计算与协议 | 回到逐题证据 |
|---|---|---|
| 表 1 主表 | [跨数据集列映射](../paper_p5_final/main_table.json)、[P5 一次性终评协议](../paper_p5_final/protocol.json)、[新来源绝对准确率区间](../paper_p5_final/accuracy_intervals.json) | [P1 原序与各排列](../paper_p1_baselines/questions.tsv)、[P4 9B](../paper_p4_scale_9b/questions.jsonl.gz)、[P5 题对及各臂预测](../paper_p5_final/questions.jsonl.gz) |
| 表 2 消融与双流决策 | [4B/9B 同来源配对](../paper_p4_scale_9b/metrics.json)、[P2 门禁](../paper_p2_dual_stream/protocol.json) | [P2 五折逐题](../paper_p2_dual_stream/questions.jsonl.gz)、[门禁独立复算](../paper_p2_dual_stream/independent_recount.json) |
| 图 2 调用率与实测延迟 | [P3a 协议](../paper_p3a_routing/protocol.json)、[候选点统计](../paper_p3a_routing/metrics.json)、[非支配点索引](../paper_p3a_routing/pareto_points.json)、[9B 曲线](../paper_p4_scale_9b/pareto_9b.png) | [P3a 两动作反事实记录](../paper_p3a_routing/questions.jsonl.gz)、[P6c 逐题实测](../paper_p6_mechanisms/questions.jsonl.gz) |
| 表 3 回答与路由互换 | [早期 GRPO 协议](../interactive_grpo_v2/protocol.json)、[逐种子及 called_marked 分层](../interactive_grpo_v2/official_metrics.json) | [官方逐题](../interactive_grpo_v2/official_questions.tsv)、[动作互换](../interactive_grpo_v2/route_changes.tsv)、[独立复算](../interactive_grpo_v2/endpoint_recount.json) |
| 表 4 配对与干预 | [P6 原协议](../paper_p6_mechanisms/protocol.json)、[整组区间和干预覆盖](../paper_p6_mechanisms/metrics.json) | [同图题对、干预及计时](../paper_p6_mechanisms/questions.jsonl.gz)、[独立复算](../paper_p6_mechanisms/independent_recount.json) |
| 表 5 系统成本 | [各臂时间和 token](../paper_p6_mechanisms/metrics.json)、[P1 全开发集分阶段耗时](../paper_p1_baselines/dev_pipeline_latency.json) | [补测协议](../paper_p6_mechanisms/protocol_amendment.json)、[78 + 22 的来源映射](../paper_p6_mechanisms/segments.json)、[正式与额外请求核算](../paper_p6_mechanisms/systems_cost_recount.json) |

## 重建与核验

在仓库根目录运行以下命令。第一条使用 Python 标准库，把封存的 JSON 重新渲染为表格，与正文逐字符比较。第二条使用 Matplotlib 生成 300 dpi 的图 2。将 `--write` 传给渲染脚本可从相同来源更新 HTML 注释之间的表格。图左的连线连接同方法下实际网格的非支配点，图右仅显示测过的策略，题间停机和模型初始化单列。

```sh
python reports/ag_agent_paper/render.py
python reports/ag_agent_paper/render.py --figure
```

各阶段表中正确数、开销与来源在本次汇编前已经过独立复算。下面给出从 P6 逐题文件重新核对实测条数和报告指纹的最小例子。全套复评所需适配器、物理前向和服务端原始回执的 NAS 位置见阶段审计文件。[9B 权重与输入指纹](../paper_p4_scale_9b/audit.json) · [P5 审计](../paper_p5_final/audit.json) · [P6 审计](../paper_p6_mechanisms/audit.json)

```python
import gzip
import hashlib
import json
from pathlib import Path

report = Path("reports/paper_p6_mechanisms")
manifest = json.loads((report / "manifest.json").read_text())
for name, expected in manifest["files"].items():
    assert hashlib.sha256((report / name).read_bytes()).hexdigest() == expected
with gzip.open(report / "questions.jsonl.gz", "rt") as rows:
    measured = sum(json.loads(line)["stage"] == "live" for line in rows)
assert measured == manifest["profile_measurements"] == 900
```

## 协议偏离及其影响

- P2 采用训练折外门禁后判定 No-Go。P4–P6 沿用单流显式融合。表 3 所示早期负结果与未执行的 P3b 对应不同实验。9B 是同系列规模复现，7B 跨系列分支不在批准范围。
- P5 从冻结候选中保留两道题都得到 Gemini 3.8 Flash 有效参考答案的照片。标签来自同一模型。题型配额和事件独立程度以实际入选构成及可追溯元数据为准。[机器标注验收](../paper_p5_gemini_only/README.md)
- P6c 为无客户端缓存的实际调用，供应端可能复用输入。前两种子连续完成，末种子分两段，初始化分别为 47.33 和 39.34 秒。1,756 次物理请求中，正式 858 次，额外 898 次。没有用量回执的尝试费用未知。表 5 适合回答成功完成整题时的服务开销。预算全部运行时应使用含中断的总账。[系统用量复算](../paper_p6_mechanisms/systems_cost_recount.json)
