# MQ182 · 双侧局部深度线索与几何歧义索引

用途　定位本阶段代码、生成结果和后续计划。命令、复算依赖和场景边界见[报告](../reports/mq182_ambiguity/README.md)。各条目为本轮使用文件，统计与图表由相应脚本生成。

|文件|输入、用途与输出|
|---|---|
|[scripts/mq182_data.py](../scripts/mq182_data.py)|由历史训练骨架和留人结果生成几何、上下文及错时索引。|
|[scripts/mq182_worlds.py](../scripts/mq182_worlds.py)|用单张计算卡生成每个机位的四个候选及连续分差。|
|[scripts/mq182_check.py](../scripts/mq182_check.py)|在 CPU 用根的乘积与标定矩阵验证投影和分差。|
|[scripts/mq182_stats.py](../scripts/mq182_stats.py)|按六种线索统计各端及配对状态，枚举符号噪声。|
|[scripts/mq182_audit.py](../scripts/mq182_audit.py)|用独立符号区间和组合枚举复核推断。|
|[scripts/mq182_plot.py](../scripts/mq182_plot.py)|从结果汇总绘制确定率与错误风险。|
|[tests/test_mq182.py](../tests/test_mq182.py)|用 unittest 运行几何、重根、错时与两套公式测试。|
|[tests/test_mq182_stats.py](../tests/test_mq182_stats.py)|用 unittest 验证状态划分、对照和统计量。|
|[reports/mq182_ambiguity/protocol.md](../reports/mq182_ambiguity/protocol.md)|固定分母、排序、局部观察和假设偏差。|
|[reports/mq182_ambiguity/README.md](../reports/mq182_ambiguity/README.md)|结果与复算说明。|
|[reports/mq182_ambiguity/support.json](../reports/mq182_ambiguity/support.json)|data 生成的训练分母和投影范围。|
|[reports/mq182_ambiguity/results.json](../reports/mq182_ambiguity/results.json)|stats 生成的配对、分人和线索错误情景统计。|
|[reports/mq182_ambiguity/recount.json](../reports/mq182_ambiguity/recount.json)|check 生成的几何误差、边界差异与运行开销。|
|[reports/mq182_ambiguity/check.json](../reports/mq182_ambiguity/check.json)|audit 生成的独立复核汇总。|
|[reports/mq182_ambiguity/effects.svg](../reports/mq182_ambiguity/effects.svg)|plot 生成的双面板结果图。|
|[reports/mq182_ambiguity/next.md](../reports/mq182_ambiguity/next.md)|下一轮训练图深度线索的核验方案。|
|[paper/human_spatial_v4/ambiguity.md](../paper/human_spatial_v4/ambiguity.md)|方法篇的英文几何分析与证据限制。|
|[docs/file_index_mq182.md](file_index_mq182.md)|本轮索引。|
