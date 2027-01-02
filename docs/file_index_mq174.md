# MQ174 文件索引

按[实验报告](../reports/mq174_transfer/README.md)运行和复核。以下逐项说明状态、用途及主要输入输出。沿用 [MQ173](file_index_mq173.md) 的几何定义。已跟踪脚本、测试和汇总可公开复核。Depth Pro 按固定版本获取，合成检查和图表可重建。复现实图结果还需历史训练快照、姿态和模型预测封存。原图、深度场、逐题命中和完整日志只在本机留存。

|文件|状态|作用|
|---|---|---|
|[scripts/mq174_roster.py](../scripts/mq174_roster.py)|使用中|训练归档和旧候选 → 61 题、18 张请求、交集与原开销|
|[scripts/mq174_capture.py](../scripts/mq174_capture.py)|使用中|离线图像请求和固定模型 → 分批深度、焦距、计时与封存|
|[scripts/mq174_policy.py](../scripts/mq174_policy.py)|使用中|由 readout 调用，将同一双视图几何转换为六组候选和回退|
|[scripts/mq174_readout.py](../scripts/mq174_readout.py)|使用中|候选清单与两批深度 → 无答案预测、覆盖与摘要|
|[scripts/mq174_stats.py](../scripts/mq174_stats.py)|使用中|由 score 调用，配对判断 → 分组结果、精确检验和重抽区间|
|[scripts/mq174_score.py](../scripts/mq174_score.py)|使用中|预测封存和训练白名单 → 61 题计数与 609 题换算|
|[scripts/mq174_audit.py](../scripts/mq174_audit.py)|使用中|封存预测和可选命中记录 → 独立几何、计数和区间验证|
|[scripts/mq174_plot.py](../scripts/mq174_plot.py)|使用中|汇总计数 → SVG 图|
|[tests/test_mq174.py](../tests/test_mq174.py)|使用中|合成输入 → 方向、回退、分组及完整性检查|
|[reports/mq174_transfer/protocol.md](../reports/mq174_transfer/protocol.md)|冻结|冻结样本、判据、对照和计费|
|[reports/mq174_transfer/README.md](../reports/mq174_transfer/README.md)|使用中|阅读入口，含结果边界、运行环境和复算命令|
|[reports/mq174_transfer/coverage.json](../reports/mq174_transfer/coverage.json)|生成|readout 输出的重合、成本与覆盖率|
|[reports/mq174_transfer/results.json](../reports/mq174_transfer/results.json)|生成|score 输出的分方法、分组和配对结果|
|[reports/mq174_transfer/check.json](../reports/mq174_transfer/check.json)|生成|audit 输出的复核范围|
|[reports/mq174_transfer/effects.svg](../reports/mq174_transfer/effects.svg)|生成|plot 输出的直接判断与回退分解图|
|[reports/mq174_transfer/next.md](../reports/mq174_transfer/next.md)|计划|固定复查成本的后续方案|
|[paper/human_spatial_v4/routing.md](../paper/human_spatial_v4/routing.md)|草稿|英文论文工作稿的机制检验附录|
|[docs/file_index_mq174.md](../docs/file_index_mq174.md)|使用中|本次清单，按路径定位用途和状态|
