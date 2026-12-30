# MQ170 · 取点预警、核心方法和论文材料

本页按相对路径索引本阶段研究材料。复现从[报告](../reports/mq170_warning/README.md)开始。原始日志、训练侧标记、判分掩码及运行快照只保存在本地运行归档中。

|文件|用途与状态|
|---|---|
|[scripts/mq170_policy.py](../scripts/mq170_policy.py)|在用。锁定程序读取原票、深度、尺度与部位，返回八组标记及边界平局。|
|[scripts/mq170_lock.py](../scripts/mq170_lock.py)|在用。输入已封存的历史运行目录，重建取点、标记、原答和费用，输出本机数组和覆盖。|
|[scripts/mq170_stats.py](../scripts/mq170_stats.py)|在用。供评分程序把固定标记与布尔错误掩码转为配对、分组及精确随机统计。|
|[scripts/mq170_score.py](../scripts/mq170_score.py)|在用。输入运行根、封存目录与校验值，仅对 64 个训练键判分，输出掩码、汇总及有条件的直答结果。|
|[scripts/mq170_audit.py](../scripts/mq170_audit.py)|在用。独立复核排序，提供计分封存时复算统计，不读参考答案。|
|[tests/test_mq170.py](../tests/test_mq170.py)|在用。unittest 发现运行，18 个合成例核验等预算、置换、排序和条件回退。|
|[reports/mq170_warning/README.md](../reports/mq170_warning/README.md)|在用。查看解释、统计与复现命令。需要历史归档才能回放。|
|[reports/mq170_warning/protocol.md](../reports/mq170_warning/protocol.md)|归档。提取标记前登记的比较、停止条件、费用与分母。|
|[reports/mq170_warning/coverage.json](../reports/mq170_warning/coverage.json)|生成。锁定程序汇总部位、边界、取样开销和原账单，不含逐题答案。|
|[reports/mq170_warning/results.json](../reports/mq170_warning/results.json)|生成。评分程序输出分组、错误交集、超几何和配对区间供复核。|
|[reports/mq170_warning/effects.svg](../reports/mq170_warning/effects.svg)|生成。根据统计表绘制同预算检错比较，随报告查看。|
|[reports/mq170_warning/next.md](../reports/mq170_warning/next.md)|在用。查阅冻结的核心步骤、证据边界、原题外部验证和候选诊断。|
|[paper/human_spatial_v4/README.md](../paper/human_spatial_v4/README.md)|更新。方法论文入口，区分原版复测和历史开发结果，保留初期分析。|
|[paper/human_spatial_v4/warning.md](../paper/human_spatial_v4/warning.md)|在用。根据核验过的训练侧计数撰写的英文附录草稿。|
|[docs/file_index_mq170.md](../docs/file_index_mq170.md)|在用。本索引。按路径定位本阶段可复核材料。|
