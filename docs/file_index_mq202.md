# MQ202 文件索引

用途　以仓库根目录为基准，按照[报告](../reports/mq202_axes/README.md)的复现命令分阶段调用。脚本是本阶段实现，测试用 unittest 发现模式。原始响应、候选坐标与逐图结果存放在本机收据目录。

| 路径 | 用途与用法 |
|---|---|
| [scripts/mq202_axes.py](../scripts/mq202_axes.py) | 供锁定和核验脚本调用，读原图姿态，构建单轴候选、二次式与风险排序。 |
| [scripts/mq202_lock.py](../scripts/mq202_lock.py) | 读取冻结响应和原回归器，单 GPU 回归并与 CPU 对算，在评价前锁定六路信号。 |
| [scripts/mq202_stats.py](../scripts/mq202_stats.py) | 供评分模块调用，计算错误排序 AUROC、整人重抽与复查命中数。 |
| [scripts/mq202_score.py](../scripts/mq202_score.py) | 核验风险收据，载入旧目标，生成分组、主比较和本机重抽结果。 |
| [scripts/mq202_audit.py](../scripts/mq202_audit.py) | 从原始坐标重构姿态，用累计秩复核方向与加权 AUROC，输出审计摘要。 |
| [scripts/mq202_plot.py](../scripts/mq202_plot.py) | 从 results.json 生成 SVG 比较图，使用标准库。 |
| [tests/test_mq202_axes.py](../tests/test_mq202_axes.py) | 合成测试坐标、轴排序、缺失和二次式。 |
| [tests/test_mq202.py](../tests/test_mq202.py) | 合成测试并列、无穷值、预算与整人抽样。 |
| [reports/mq202_axes/protocol.md](../reports/mq202_axes/protocol.md) | 冻结的样本、算法、评价和下一步判断依据。 |
| [reports/mq202_axes/README.md](../reports/mq202_axes/README.md) | 实测数据、结果边界、成本和复现命令。 |
| [reports/mq202_axes/work.json](../reports/mq202_axes/work.json) | 运行生成，枚举计数和单卡数值对算。 |
| [reports/mq202_axes/results.json](../reports/mq202_axes/results.json) | 评分生成，完整统计和检错对照。 |
| [reports/mq202_axes/audit.json](../reports/mq202_axes/audit.json) | 独立验证生成，覆盖和偏差。 |
| [reports/mq202_axes/effects.svg](../reports/mq202_axes/effects.svg) | 绘图生成，排序、复查及位置分组。 |
| [reports/mq202_axes/next.md](../reports/mq202_axes/next.md) | 下轮计划，分开检验人物选择和可测性。 |
| [paper/human_spatial_v4/direction_risk.md](../paper/human_spatial_v4/direction_risk.md) | 论文讨论素材，说明检错与人物身份的边界。 |
| [docs/file_index_mq202.md](../docs/file_index_mq202.md) | 本轮可追踪文件索引。 |
