# MQ200 · 动作主体选择文件索引

用途　衔接[项目索引](file_index.md)。先读[实验报告](../reports/mq200_actor/README.md)。逐图向量、关节、预测、模型和完整日志保留本机。

| 路径 | 用途与状态 |
|---|---|
|[`scripts/mq200_policy.py`](../scripts/mq200_policy.py)|单图裁剪、上肢分数、并列处理与动作对比选人。|
|[`scripts/mq200_capture.py`](../scripts/mq200_capture.py)|检查 CLIP 版本和像素摘要，按图保存候选向量、原始分数及选择。|
|[`scripts/mq200_lock.py`](../scripts/mq200_lock.py)|冻结全部候选人的留人预测和所选结果，对照历史三路线。|
|[`scripts/mq200_stats.py`](../scripts/mq200_stats.py)|同一时刻配对计分、个体汇总、位置损益和随机期望。|
|[`scripts/mq200_score.py`](../scripts/mq200_score.py)|预测后接入参考位置和目标，保留逐对失败与汇总。|
|[`scripts/mq200_audit.py`](../scripts/mq200_audit.py)|用标量距离、特征内积、逐对枚举核对位置和配对统计。|
|[`scripts/mq200_plot.py`](../scripts/mq200_plot.py)|由汇总生成七种路线及共同作答结果图。|
|[`tests/test_mq200_policy.py`](../tests/test_mq200_policy.py)|测试裁剪、并列、缺失、角度和分数差。|
|[`tests/test_mq200_lock.py`](../tests/test_mq200_lock.py)|测试人框索引、拒绝无效编号和向量匹配。|
|[`tests/test_mq200.py`](../tests/test_mq200.py)|测试配对、位置变化与随机选择期望。|
|[`reports/mq200_actor/protocol.md`](../reports/mq200_actor/protocol.md)|事前固定三条文本、对照和主比较。|
|[`reports/mq200_actor/README.md`](../reports/mq200_actor/README.md)|结果、限制和复算入口。|
|[`reports/mq200_actor/work.json`](../reports/mq200_actor/work.json)|生成，图像数、候选数、耗时与峰值显存。|
|[`reports/mq200_actor/lock.json`](../reports/mq200_actor/lock.json)|生成，回归预测数、覆盖与历史误差。|
|[`reports/mq200_actor/results.json`](../reports/mq200_actor/results.json)|生成，逐人、分组、改对与误伤、面积排序及对照。|
|[`reports/mq200_actor/audit.json`](../reports/mq200_actor/audit.json)|生成，重算范围与差异。|
|[`reports/mq200_actor/effects.svg`](../reports/mq200_actor/effects.svg)|生成，双机位成绩和未答损失。|
|[`reports/mq200_actor/next.md`](../reports/mq200_actor/next.md)|计划，固定最大框的膝点测量与视频主项。|
|[`paper/human_spatial_v4/motion_selection.md`](../paper/human_spatial_v4/motion_selection.md)|论文材料，主体选择的负结果和可答范围。|
|[`docs/file_index_mq200.md`](file_index_mq200.md)|本文件，目录导航。|
