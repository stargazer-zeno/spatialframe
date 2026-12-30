# MQ159 · 冲突复查与成本对照

2026-12-30。用于接续[嵌套分组实验](../reports/mq159_nested/README.md)。研究材料只涉及原有训练记录，正式集未使用。

|文件|用途|
|---|---|
|[scripts/mq159_data.py](../scripts/mq159_data.py)|版本约束、组划分与配色观测的对齐|
|[scripts/mq159_gate.py](../scripts/mq159_gate.py)|冲突收益复查器、等维对照与回退|
|[scripts/mq159_fit.py](../scripts/mq159_fit.py)|双层分组拟合、计时和参数封存|
|[scripts/mq159_replay.py](../scripts/mq159_replay.py)|核方程、增广最小二乘与反转外折答案后的复算|
|[scripts/mq159_score.py](../scripts/mq159_score.py)|强制额度、自然决策及配对区间|
|[scripts/mq159_cost.py](../scripts/mq159_cost.py)|只根据已有观察选择复查对象的费用诊断|
|[tests/test_mq159_gate.py](../tests/test_mq159_gate.py)|输入与标签隔离、方向、零分、回归拟合|
|[tests/test_mq159_score.py](../tests/test_mq159_score.py)|配额、同分、排序与篡改检测|
|[tests/test_mq159_cost.py](../tests/test_mq159_cost.py)|调用前分层配额与范围|
|[reports/mq159_nested/README.md](../reports/mq159_nested/README.md)|训练结果、成本与复现命令|
|[reports/mq159_nested/protocol.md](../reports/mq159_nested/protocol.md)|拟合前研究假设和比较方案|
|[reports/mq159_nested/runtime.md](../reports/mq159_nested/runtime.md)|首轮退出后、拟合前的设备变更|
|[reports/mq159_nested/ranking.md](../reports/mq159_nested/ranking.md)|打开成绩前的排序分析补充|
|[reports/mq159_nested/cost.md](../reports/mq159_nested/cost.md)|打开成绩后的费用诊断协议|
|[reports/mq159_nested/next.md](../reports/mq159_nested/next.md)|未训练的四分之一转反例设计|
|[reports/mq159_nested/replay.json](../reports/mq159_nested/replay.json)|独立复算误差与覆盖率|
|[reports/mq159_nested/summary.json](../reports/mq159_nested/summary.json)|双模型各策略、各外折、配对区间与同等改答数对照|
|[reports/mq159_nested/cost.json](../reports/mq159_nested/cost.json)|调用前准入、输入量、得失和均匀抽取期望|
|[docs/file_index_mq159.md](../docs/file_index_mq159.md)|本轮公开索引|

复现依赖 [MQ16](../reports/mq16_body/README.md) 训练计划和隐藏状态、MQ69 的 data 目录中 seal.json、meta.npz、q4_mirror.npz、q8_mirror.npz、[MQ151](../reports/mq151_binding/README.md) 的 a/inputs 以及 [MQ158](../reports/mq158_frame/README.md) 的核参数和折外结果。具体摘要在输入代码与主表中。本次 MQ159 拟合 seal.json 的 SHA-256 为 `b4e6fc9096b155d0fd10a5be47f67376dab1afedf741b46f95fcb9b13eb788ba`。以上运行档案、每题记录和模型不随 Git 分发。Git 中的三份结果只含聚合信息。
