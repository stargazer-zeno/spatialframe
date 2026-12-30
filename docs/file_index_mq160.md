# MQ160 · 直角旋转与冻结复查器

2026-12-30。接续[参考系与可靠视觉证据](../reports/mq159_nested/next.md)。本轮仅用原有训练题。先读[结果](../reports/mq160_roll/README.md)和[干预协议](../reports/mq160_roll/protocol.md)。

|文件|用途|
|---|---|
|[scripts/mq160_plan.py](../scripts/mq160_plan.py)|训练问题清单、方向标记、同题置换与无插值旋转|
|[scripts/mq160_kernel.py](../scripts/mq160_kernel.py)|冻结训练折交叉核与原图重放|
|[scripts/mq160_extract.py](../scripts/mq160_extract.py)|单卡首批校验与未见视图表示提取|
|[scripts/mq160_decisions.py](../scripts/mq160_decisions.py)|分解、保幅对照与等额选择|
|[scripts/mq160_apply.py](../scripts/mq160_apply.py)|无标签计算复查决策并封存|
|[scripts/mq160_verify.py](../scripts/mq160_verify.py)|独立方阵核、线性门控与首批重提验证|
|[scripts/mq160_score.py](../scripts/mq160_score.py)|原题统计、配对区间与供体置换检查|
|[tests/test_mq160_kernel.py](../tests/test_mq160_kernel.py)|旋转顺序、数值反例、归一化与同题条件|
|[tests/test_mq160_decisions.py](../tests/test_mq160_decisions.py)|零分、收缩、配额、置换|
|[tests/test_mq160_score.py](../tests/test_mq160_score.py)|能量、原题配对与干预决策|
|[reports/mq160_roll/README.md](../reports/mq160_roll/README.md)|结果、证据限制及复现命令|
|[reports/mq160_roll/protocol.md](../reports/mq160_roll/protocol.md)|干预前固定的比较条件|
|[reports/mq160_roll/original.json](../reports/mq160_roll/original.json)|原四视图读出及去图零响应复算|
|[reports/mq160_roll/verify4.json](../reports/mq160_roll/verify4.json)|4B 独立数值验证与首批决策漂移|
|[reports/mq160_roll/verify8.json](../reports/mq160_roll/verify8.json)|8B 独立数值验证与首批决策漂移|
|[reports/mq160_roll/summary.json](../reports/mq160_roll/summary.json)|响应、原题复查、配对区间、各组与等额结果|
|[reports/mq160_roll/next.md](../reports/mq160_roll/next.md)|下一轮同主题研究设计|
|[docs/file_index_mq160.md](../docs/file_index_mq160.md)|本阶段索引|

复现需保留 [MQ16](../reports/mq16_body/README.md) 训练图片、计划及两套表示，[MQ69](../reports/mq69_agent/README.md) 的配色记录、[MQ151](../reports/mq151_binding/README.md) 的姿态输出、[MQ158](../reports/mq158_frame/README.md) 及 [MQ159](../reports/mq159_nested/README.md) 的封存参数。公开模型须匹配版本及本地下载凭证。计划、决策和参数摘要在汇总中。Git 不含权重、图像、逐题响应、服务器凭据或完整运行缓存。
