# MQ166 · 测量偏好能否迁移至身体动作判断

按下表从报告进入协议和复算。历史模型输出、题目、四折名单、逐题预测、训练权重及日志保留在原归档，公开汇总不能独立还原输入。各命令的参数顺序见[复现段落](../reports/mq166_preference/README.md)。

|路径|用途与状态|
|---|---|
|[scripts/mq166_policy.py](../scripts/mq166_policy.py)|现用库。封存和复核调用，从定向分差计算特征、岭回归、候选切换和随机对照。|
|[scripts/mq166_lock.py](../scripts/mq166_lock.py)|现用命令。读取四折与存档响应，封存不读答案的预测、教学键、覆盖及摘要。|
|[scripts/mq166_reference.py](../scripts/mq166_reference.py)|现用命令。按外折教学键解码训练答案，输出相同训练行的答案监督对照。|
|[scripts/mq166_score.py](../scripts/mq166_score.py)|现用命令。验证两层封存及四折身份后计分，输出分层、成本、随机对照与成组区间。|
|[scripts/mq166_audit.py](../scripts/mq166_audit.py)|现用命令。根据封存与计分文件复算拟合和分项，输出决策重叠及复核计数。|
|[tests/test_mq166.py](../tests/test_mq166.py)|现用测试。用 unittest 发现运行，检查特征、方向、训练隔离与统计等行为。|
|[reports/mq166_preference/README.md](../reports/mq166_preference/README.md)|现用报告。含复现命令、结果、限制与停止理由，先读本页。|
|[reports/mq166_preference/protocol.md](../reports/mq166_preference/protocol.md)|事前方案。定义测量偏好、模型、配对对照、资源和迁移条件。|
|[reports/mq166_preference/coverage.json](../reports/mq166_preference/coverage.json)|生成。lock 输出的汇总，列出教学和目标分歧、改答及覆盖。|
|[reports/mq166_preference/summary.json](../reports/mq166_preference/summary.json)|生成。score 的训练侧汇总，按模型、分层、对照和随机模拟查阅。|
|[reports/mq166_preference/audit.json](../reports/mq166_preference/audit.json)|生成。audit 的复算结果和两种选择的交集。|
|[reports/mq166_preference/effects.svg](../reports/mq166_preference/effects.svg)|生成图。按 summary.json 中各模型 total.vs_base 绘制全体差值和区间。|
|[reports/mq166_preference/next.md](../reports/mq166_preference/next.md)|现用接续。测量可复用性检查、命令与下一步拟比较的固定证据规则。|
|[docs/file_index_mq166.md](../docs/file_index_mq166.md)|现用索引。定位本阶段公开文件。|
