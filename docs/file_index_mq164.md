# MQ164 文件索引

从[报告](../reports/mq164_replace/README.md)查看输入、执行顺序和复现命令。逐题响应、错配样本与运行日志留在原运行目录，Git 仅含实现和汇总。

|路径|用途与状态|
|---|---|
|[scripts/mq164_policy.py](../scripts/mq164_policy.py)|活动库。供 lock 将格子和配色分差转为候选替换决策、同额排序和分组错配样本。|
|[scripts/mq164_inputs.py](../scripts/mq164_inputs.py)|活动库。按历史封存核对 MQ86 的双腕、人物、原图、顺序和 Full 交集，输出未接答案的面板。|
|[scripts/mq164_lock.py](../scripts/mq164_lock.py)|活动入口。读取原训练归档与姿态缓存，写出封存决策、费用和可用范围。|
|[scripts/mq164_score.py](../scripts/mq164_score.py)|活动入口。连接封存结果、训练侧别、固定框与参考腕，输出成组比较和分布。|
|[scripts/mq164_audit.py](../scripts/mq164_audit.py)|活动入口。重建替换、排序及错配并核对计数，补充旧提示比较。|
|[tests/test_mq164.py](../tests/test_mq164.py)|活动测试。用 unittest 发现该文件，合成输入检验符号、阈值、同额名单与供体分布。|
|[reports/mq164_replace/README.md](../reports/mq164_replace/README.md)|活动报告。含主结果、成本、限制与复现命令。|
|[reports/mq164_replace/protocol.md](../reports/mq164_replace/protocol.md)|冻结方案。列出原始假设、分母、判据、配额与比较。|
|[reports/mq164_replace/coverage.json](../reports/mq164_replace/coverage.json)|生成汇总。lock 输出的覆盖、冲突、改答量和成本。|
|[reports/mq164_replace/summary.json](../reports/mq164_replace/summary.json)|生成汇总。score 输出的各项计数、分组区间、错配模拟和腕点子组。|
|[reports/mq164_replace/audit.json](../reports/mq164_replace/audit.json)|生成汇总。audit 输出的计数、模拟复查量和提示对照。|
|[reports/mq164_replace/next.md](../reports/mq164_replace/next.md)|计划与覆盖。复算 MQ84 和 MQ85 可配组，列出侧别与代号对照。尚未测效应。|
|[docs/file_index_mq164.md](../docs/file_index_mq164.md)|活动索引。本页逐项定位实现和产物。|
