# MQ201 文件索引

用途　从[报告](../reports/mq201_knees/README.md)的命令定位实现、复算材料及计划。路径相对仓库根。脚本均为本次活动实现，测试使用 unittest 发现模式。逐图姿态、原始响应、评分明细和视频不随汇总分发。

| 路径 | 用途与用法 |
|---|---|
| [scripts/mq201_capture.py](../scripts/mq201_capture.py) | 运行姿态环境命令，输入已验 RGB 和原检测记录，输出三套 RTMW 测量及原始膝点响应。 |
| [scripts/mq201_apply.py](../scripts/mq201_apply.py) | 在单卡运行冻结回归，输入采集收据和按人参数，输出五路方向与有效标记。 |
| [scripts/mq201_stats.py](../scripts/mq201_stats.py) | 供计分模块调用，输入方向及评价资料，返回距离、分组和成败计数。 |
| [scripts/mq201_score.py](../scripts/mq201_score.py) | 在 CPU 核验预测收据后载入参考记录，生成汇总及本机明细。 |
| [scripts/mq201_audit.py](../scripts/mq201_audit.py) | 由原始响应独立解码、重计分组和重抽统计，写出核验摘要。 |
| [scripts/mq201_plot.py](../scripts/mq201_plot.py) | 从汇总生成对照图，仅需 Python 标准库。 |
| [tests/test_mq201_capture.py](../tests/test_mq201_capture.py) | 合成测试裁剪、边界和原始响应提取。 |
| [tests/test_mq201_apply.py](../tests/test_mq201_apply.py) | 合成测试侧别复原、成对回退与单点失效。 |
| [tests/test_mq201.py](../tests/test_mq201.py) | 合成测试交换距离、拒答和按人聚合。 |
| [reports/mq201_knees/protocol.md](../reports/mq201_knees/protocol.md) | 事前固定的对照、计算条件与主比较，配合计分说明阅读。 |
| [reports/mq201_knees/clarification.md](../reports/mq201_knees/clarification.md) | 计分前更正方案末段 L 的含义，保留三列原始标签映射。 |
| [reports/mq201_knees/README.md](../reports/mq201_knees/README.md) | 阶段结论、范围、成本和复现命令入口。 |
| [reports/mq201_knees/work.json](../reports/mq201_knees/work.json) | 生成物，采集耗时、模型摘要和原图误差。 |
| [reports/mq201_knees/lock.json](../reports/mq201_knees/lock.json) | 生成物，方向推理工作量、资源和数值核对。 |
| [reports/mq201_knees/results.json](../reports/mq201_knees/results.json) | 生成物，所有分组、按人汇总和测量变化。 |
| [reports/mq201_knees/audit.json](../reports/mq201_knees/audit.json) | 生成物，独立核验的覆盖和差异计数。 |
| [reports/mq201_knees/effects.svg](../reports/mq201_knees/effects.svg) | 生成物，展示定位与答题效果的比较。 |
| [reports/mq201_knees/next.md](../reports/mq201_knees/next.md) | 下轮计划，用原生轴响应检验关节不确定性。 |
| [paper/human_spatial_v4/automatic_knees.md](../paper/human_spatial_v4/automatic_knees.md) | 供方法论文讨论使用，区分参考干预与自动测量。 |
| [docs/file_index_mq201.md](../docs/file_index_mq201.md) | 本轮新增文件用途和交接索引。 |
