# MQ173 · 真实图像中的相机与人体方向

本页提供本轮文件的用途、输入和输出。按[主报告](../reports/mq173_rgb/README.md)复算，按[事前方案](../reports/mq173_rgb/protocol.md)解读。同一训练图、深度图、答案、模型权重和原始日志仅在本机保留。

|文件|用途与状态|
|---|---|
|[scripts/mq173_roster.py](../scripts/mq173_roster.py)|在用。读 MQ33、79、80、138、167 等训练封存，核验 91 张图和原候选，分开写图像请求与候选、侧别、旧判定。|
|[scripts/mq173_capture.py](../scripts/mq173_capture.py)|在用。单卡读本地权重和图像请求，按原顺序生成原图和镜像深度、焦距、计时、硬件与版本记录。|
|[scripts/mq173_geometry.py](../scripts/mq173_geometry.py)|在用。供读出程序调用，用局部深度和关节产生匿名次序，双视图合并后还原身体侧别。|
|[scripts/mq173_readout.py](../scripts/mq173_readout.py)|在用。核验不相交的两个推理分片，组装六种读出及原始回退，输出无答案封存和覆盖统计。|
|[scripts/mq173_stats.py](../scripts/mq173_stats.py)|在用。由评分程序调用，计算共同出结果时的纠正、损失以及整组重抽区间。|
|[scripts/mq173_score.py](../scripts/mq173_score.py)|在用。按已锁定的 67 个训练标识评分并比对旧错记录，输出答对数、分层结果和本机命中矩阵。|
|[scripts/mq173_audit.py](../scripts/mq173_audit.py)|在用。按初始像素索引、相机矩阵和行列式复算方向。评分后用命中矩阵独立核查计数和重抽。|
|[scripts/mq173_plot.py](../scripts/mq173_plot.py)|在用。由汇总 JSON 绘制对比图，仅需标准库。|
|[tests/test_mq173.py](../tests/test_mq173.py)|在用。构造姿态检验成像、镜像、三维朝向、退化和缺失。|
|[tests/test_mq173_cross.py](../tests/test_mq173_cross.py)|在用。固定种子构造深度和坐标，比较两套计算结果，并检验横向分量导致的反序。|
|[tests/test_mq173_effects.py](../tests/test_mq173_effects.py)|在用。人工构造两组预测检验固定分母、回退、同票及区间计数，无真实答案。|
|[reports/mq173_rgb/protocol.md](../reports/mq173_rgb/protocol.md)|归档。事前规定对照、条件、缺失、试运行、评分与后续判断依据。|
|[reports/mq173_rgb/README.md](../reports/mq173_rgb/README.md)|在用。阅读主要结果、反例、成本、适用范围和复现实验的命令。|
|[reports/mq173_rgb/coverage.json](../reports/mq173_rgb/coverage.json)|生成。无答案阶段的覆盖、缺失、双视图冲突、分片耗时与峰值显存。|
|[reports/mq173_rgb/results.json](../reports/mq173_rgb/results.json)|生成。开发训练归档各组、各方法的成对计数和区间，包含全量换算。|
|[reports/mq173_rgb/check.json](../reports/mq173_rgb/check.json)|生成。独立重算的范围、决策数、统计表数及重抽次数。|
|[reports/mq173_rgb/effects.svg](../reports/mq173_rgb/effects.svg)|生成。对比工具判断、回退和最终回答，见绘图程序。|
|[reports/mq173_rgb/next.md](../reports/mq173_rgb/next.md)|计划。按本轮结果安排下一次可区分方案的主线实验。|
|[paper/human_spatial_v4/rgb.md](../paper/human_spatial_v4/rgb.md)|在用。人体空间推理方法篇的英文真实图像实验草稿。|
|[docs/file_index_mq173.md](../docs/file_index_mq173.md)|在用。本阶段索引。|
|[scripts/mq173_coupling.py](../scripts/mq173_coupling.py)|在用。读取封存预测，按肩线方向和候选映射的乘积分层。用评分后的命中矩阵复核各层之和。|
|[tests/test_mq173_coupling.py](../tests/test_mq173_coupling.py)|在用。构造完整符号组合，核对分层与重复映射检测。|
|[reports/mq173_rgb/coupling.md](../reports/mq173_rgb/coupling.md)|归档。推理期间、汇总和评分前另记的代数诊断及其解释边界。|
|[reports/mq173_rgb/coupling.json](../reports/mq173_rgb/coupling.json)|生成。按两项方向乘积汇总的共同出票、改判、纠正和损失。|
