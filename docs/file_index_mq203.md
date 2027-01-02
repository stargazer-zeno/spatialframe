# MQ203 文件索引

用途　从[报告](../reports/mq203_visible/README.md)的命令复核本轮实现。路径以仓库根目录为准。脚本是本阶段实现，测试使用 unittest 发现。逐图候选、分数、位置及原始收据仅保存在本机。

| 路径 | 用途与用法 |
|---|---|
| [scripts/mq203_select.py](../scripts/mq203_select.py) | 按同一单图的全部与可测人框选人。供锁定脚本调用，处理并列、空集和局部编号。 |
| [scripts/mq203_lock.py](../scripts/mq203_lock.py) | 核对原始候选、方向与参数，生成六路封存选择和轨迹。 |
| [scripts/mq203_stats.py](../scripts/mq203_stats.py) | 供评分调用，计算配对收益、位置、漏答与交互。 |
| [scripts/mq203_score.py](../scripts/mq203_score.py) | 核验选择收据后读取标签与参考位置，写出完整统计和本机明细。 |
| [scripts/mq203_audit.py](../scripts/mq203_audit.py) | 按原框标量计算和逐项计数复核选人、方向、统计与重抽。 |
| [scripts/mq203_plot.py](../scripts/mq203_plot.py) | 标准库将 results.json 转为展示六路比较的 SVG。 |
| [tests/test_mq203_select.py](../tests/test_mq203_select.py) | 合成测试候选映射、严格并列、空集和索引边界。 |
| [tests/test_mq203.py](../tests/test_mq203.py) | 合成测试覆盖、位置、成败和差中差。 |
| [reports/mq203_visible/protocol.md](../reports/mq203_visible/protocol.md) | 对照、单图边界、主比较与验证规则。 |
| [reports/mq203_visible/README.md](../reports/mq203_visible/README.md) | 运行结论、复现入口、代价和限制。 |
| [reports/mq203_visible/work.json](../reports/mq203_visible/work.json) | 自动生成的候选观测计数和 CPU 用时。 |
| [reports/mq203_visible/results.json](../reports/mq203_visible/results.json) | 自动生成的主项、对照和交互统计。 |
| [reports/mq203_visible/audit.json](../reports/mq203_visible/audit.json) | 自动生成的独立检查覆盖与偏差。 |
| [reports/mq203_visible/effects.svg](../reports/mq203_visible/effects.svg) | 从完整统计生成的可视化。 |
| [reports/mq203_visible/next.md](../reports/mq203_visible/next.md) | 人体附近与远区证据对照的下一阶段计划。 |
| [paper/human_spatial_v4/selection_visibility.md](../paper/human_spatial_v4/selection_visibility.md) | 人物位置与可测性对照的论文讨论材料。 |
| [docs/file_index_mq203.md](../docs/file_index_mq203.md) | 本轮导航及用途。 |
