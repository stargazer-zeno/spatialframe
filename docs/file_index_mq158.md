# MQ158 · 人体参考系与复查实验文件索引

2026-12-30。先读[研究报告](../reports/mq158_frame/README.md)与[下一步](../reports/mq158_frame/research_plan.md)。只使用已保存的 MirrorQA 训练侧记录，未运行正式评测。

|文件|用途|
|---|---|
|[scripts/mq158_kernel.py](../scripts/mq158_kernel.py)|变换分解、通用与投影核、核岭拟合|
|[scripts/mq158_fit.py](../scripts/mq158_fit.py)|单卡确定性拟合、折外分数与封存|
|[scripts/mq158_replay.py](../scripts/mq158_replay.py)|NumPy 独立构造核、检查正规方程和重现预测|
|[scripts/mq158_score.py](../scripts/mq158_score.py)|训练组划分、配对区间和预定复查|
|[scripts/mq158_review.py](../scripts/mq158_review.py)|探索性同意规则及误伤计数|
|[scripts/mq158_matched.py](../scripts/mq158_matched.py)|按折与部位匹配改答次数，比较置信度和其他支持度|
|[tests/test_mq158_frame.py](../tests/test_mq158_frame.py)|核、置换、拟合与隔离测试|
|[tests/test_mq158_score.py](../tests/test_mq158_score.py)|独立公式、连通分组、同意与回退测试|
|[tests/test_mq158_matched.py](../tests/test_mq158_matched.py)|分层额度、并列、反向提议、空集与排除条件|
|[reports/mq158_frame/README.md](../reports/mq158_frame/README.md)|阶段报告及复现命令|
|[reports/mq158_frame/research_plan.md](../reports/mq158_frame/research_plan.md)|近期论文、竞争方法与下一步可证伪实验|
|[reports/mq158_frame/protocol.md](../reports/mq158_frame/protocol.md)|拟合前主方案|
|[reports/mq158_frame/projection.md](../reports/mq158_frame/projection.md)|拟合前追加的解析对照|
|[reports/mq158_frame/review.md](../reports/mq158_frame/review.md)|主结果之后的探索性同意比较|
|[reports/mq158_frame/matched.md](../reports/mq158_frame/matched.md)|看到同意结果后的等额对照方案|
|[reports/mq158_frame/replay.json](../reports/mq158_frame/replay.json)|两种骨干的数值复核|
|[reports/mq158_frame/summary.json](../reports/mq158_frame/summary.json)|模型版本、分组成绩、消融、修复与误伤|
|[reports/mq158_frame/agreement.json](../reports/mq158_frame/agreement.json)|五种同意规则的完整汇总|
|[reports/mq158_frame/matched.json](../reports/mq158_frame/matched.json)|同等改答次数的选择效果与对照区间|
|[reports/mq158_frame/differences.svg](../reports/mq158_frame/differences.svg)|由上述统计生成的配对差与区间图|
|[docs/file_index_mq158.md](../docs/file_index_mq158.md)|本阶段文件索引|

代码、协议、图表和聚合结果随 Git 交接。运行需要 [MQ16](../reports/mq16_body/README.md) 的训练计划和两种冻结骨干状态，以及 [MQ151](../reports/mq151_binding/README.md) 的原有姿态流程与分支收据。仅下载公开模型和数据不能替代这些有版本校验的文件。原始图片、模型权重、每题分数、运行日志与系数保留在实验存储。复核本次结果使用拟合封存摘要 `c2aaba56ea1f49fd6d8e5fd3169f5ffdedddacbffabb66578f3efa20f4f5353c`。
