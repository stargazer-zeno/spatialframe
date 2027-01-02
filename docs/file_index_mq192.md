# MQ192 · 文件索引

用途　按文件定位取样、复算和交接。脚本与测试均为本轮可用版本，调用见[本轮报告](../reports/mq192_shin/README.md)。JSON 与 SVG 为已生成结果。

|文件|用途|
|---|---|
|[scripts/mq192_geometry.py](../scripts/mq192_geometry.py)|定义单图取样、斜率、反射、标量复核和读数交集。|
|[scripts/mq192_measure.py](../scripts/mq192_measure.py)|回读 MQ188 深度及 MQ190、191 姿态，复核旧方向并封存新取样。|
|[scripts/mq192_apply.py](../scripts/mq192_apply.py)|在单卡按人重放，保存连续分差和未决预测。|
|[scripts/mq192_stats.py](../scripts/mq192_stats.py)|按机位、方向、人员及定位情况统计，保留空组。|
|[scripts/mq192_score.py](../scripts/mq192_score.py)|核验封存后接入旧目标，生成汇总及本机计分数组。|
|[scripts/mq192_audit.py](../scripts/mq192_audit.py)|标量重算、逐组复算及事后可用性分组。|
|[scripts/mq192_plot.py](../scripts/mq192_plot.py)|用 results.json 绘制 SVG。|
|[tests/test_mq192_geometry.py](../tests/test_mq192_geometry.py)|合成场景、反射边界、退化输入和支持集测试。|
|[tests/test_mq192.py](../tests/test_mq192.py)|配对判断、未决、方向与子组测试。|
|[reports/mq192_shin/protocol.md](../reports/mq192_shin/protocol.md)|测量前冻结的输入、测量、对照与解释范围。|
|[reports/mq192_shin/README.md](../reports/mq192_shin/README.md)|结果、命令和局限。|
|[reports/mq192_shin/support.json](../reports/mq192_shin/support.json)|生成的稳定读数、窗口重叠及输入规模。|
|[reports/mq192_shin/results.json](../reports/mq192_shin/results.json)|数值复核、计算耗时和显存。|
|[reports/mq192_shin/summary.json](../reports/mq192_shin/summary.json)|完整分组、方向、一致性和时刻级得失的汇总。|
|[reports/mq192_shin/check.json](../reports/mq192_shin/check.json)|标量核对计数及事后变化分组。|
|[reports/mq192_shin/effects.svg](../reports/mq192_shin/effects.svg)|双端同时答对的主比较图。|
|[reports/mq192_shin/next.md](../reports/mq192_shin/next.md)|后续拟合与配对负对照。|
|[paper/human_spatial_v4/shin_evidence.md](../paper/human_spatial_v4/shin_evidence.md)|机制分析和论文措辞建议。|
|[docs/file_index_mq192.md](../docs/file_index_mq192.md)|本轮文件入口、用途和依赖。|

使用 [MQ188](file_index_mq188.md) 的参考投影和深度索引、[MQ190](file_index_mq190.md) 的姿态、[MQ191](file_index_mq191.md) 的历史取样与预测收据。原始深度图和逐例记录依赖本机封存。运行目录见 [docs/progress.md](progress.md) 的 TASK-MQ192。其下 measure、blind、scored 和 replay 分别保存取样结果、未接入目标的预测、评测及重放文件。另有阶段命令、日志、退出码、按人和冲突分组的交叉核查、测试、环境和校验记录。活跃的归档与解码沿用原 MQ188 目录。本轮未修改原图、权重、在运行的程序或历史结果。
