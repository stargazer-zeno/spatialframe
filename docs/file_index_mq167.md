# MQ167 · 按题意选择人体测量和方向

从[报告](../reports/mq167_semantic/README.md)查看命令及证据。重放需要既有训练文件、测量及预测归档。本页只列出本轮同步的公开文件。总进度与总索引的本轮增补、行级答案和运行记录保留在本机。

|文件|用途与状态|
|---|---|
|[scripts/mq167_policy.py](../scripts/mq167_policy.py)|现用计算库。lock、fit 和 score 调用。把双侧测量转为有符号判决，求固定列表最优顺序及方向，隔离训练与留出题。|
|[scripts/mq167_lock.py](../scripts/mq167_lock.py)|现用命令。核对 MQ16、79/80、124、138，输出不含答案的观测、划分、费用与覆盖。|
|[scripts/mq167_fit.py](../scripts/mq167_fit.py)|现用命令。按外折训练白名单拟合，封存各折列表、访问摘要和留出预测。|
|[scripts/mq167_score.py](../scripts/mq167_score.py)|现用命令。封存通过后接入训练答案，输出原法与对照计数、区间、分项和样本内上界。|
|[scripts/mq167_audit.py](../scripts/mq167_audit.py)|现用命令。全排列复核最优训练值、逐行判决与分组区间，附事后给定方向的上界。|
|[scripts/mq167_direction.py](../scripts/mq167_direction.py)|补充命令。根据主表与复核结果，单独封存并评估给定方向的固定列表，输出四格及配对统计。|
|[tests/test_mq167.py](../tests/test_mq167.py)|现用测试。unittest 合成验证阈值、平局、全排列、互斥划分、分解和计数。|
|[reports/mq167_semantic/README.md](../reports/mq167_semantic/README.md)|阶段报告。读取汇总、结果边界与复现命令。|
|[reports/mq167_semantic/protocol.md](../reports/mq167_semantic/protocol.md)|主比较事前协议。明确固定项、对照、分析单位与停止条件。|
|[reports/mq167_semantic/coverage.json](../reports/mq167_semantic/coverage.json)|生成。lock 输出的五个群组、各列可用量和按路径预算。|
|[reports/mq167_semantic/lists.json](../reports/mq167_semantic/lists.json)|生成。fit 产生的四折固定优先顺序、方向与训练命中，不含逐题答案。|
|[reports/mq167_semantic/summary.json](../reports/mq167_semantic/summary.json)|生成。score 输出的配对结果及原训练样本最优固定顺序。|
|[reports/mq167_semantic/audit.json](../reports/mq167_semantic/audit.json)|生成。audit 输出的枚举数、复核数量和额外的方向对照上限。|
|[reports/mq167_semantic/direction.md](../reports/mq167_semantic/direction.md)|事后拆分方案。看到主表后登记，区分比较方向与选择测量。|
|[reports/mq167_semantic/direction.json](../reports/mq167_semantic/direction.json)|生成。direction 输出的同方向匹配对照与四格计数。|
|[reports/mq167_semantic/effects.svg](../reports/mq167_semantic/effects.svg)|生成图。左图使用 direction.json 的四格命中，右图使用 summary.json 的配对百分点差。|
|[reports/mq167_semantic/next.md](../reports/mq167_semantic/next.md)|研究决定与接续。已核对原版归档覆盖，后续迁移及未见来源验证尚未完成。|
|[paper/human_spatial_v4/measurement.md](../paper/human_spatial_v4/measurement.md)|现用英文稿。根据本次结果写方法、对照、主张与限制。与原补测研究分开。|
|[docs/file_index_mq167.md](../docs/file_index_mq167.md)|本轮索引。按路径定位公开实现、文稿、对照与汇总。|
