# MQ198 · 自动选人和人体参考系判断

用途　衔接[项目索引](file_index.md)。从[报告](../reports/mq198_people/README.md)进入结果与复算。原图、逐帧定位、权重和运行记录保留在本机。

| 路径 | 用途和状态 |
|---|---|
|[`scripts/mq198_sample.py`](../scripts/mq198_sample.py)|按训练段顺序取中间时刻，核验和旧批的像素互斥。|
|[`scripts/mq198_capture.py`](../scripts/mq198_capture.py)|读取原图，检测人和关节并保存所有候选与选择。|
|[`scripts/mq198_lock.py`](../scripts/mq198_lock.py)|应用三个冻结回归头，逐项对照 CPU，将自动回答封存。|
|[`scripts/mq198_stats.py`](../scripts/mq198_stats.py)|从定位、机位、个体和主比较统计成对结果。|
|[`scripts/mq198_score.py`](../scripts/mq198_score.py)|接入参考关节与留人记录，复核锚点，导出逐对诊断和汇总。|
|[`scripts/mq198_audit.py`](../scripts/mq198_audit.py)|独立核验四种选择、距离、方向、配对转移和区间。|
|[`scripts/mq198_plot.py`](../scripts/mq198_plot.py)|读取汇总绘制两项任务的组间差异。|
|[`tests/test_mq198_sample.py`](../tests/test_mq198_sample.py)|时刻选择、初始选择与拒选测试。|
|[`tests/test_mq198_lock.py`](../tests/test_mq198_lock.py)|留人映射、无效输入、近零方向测试。|
|[`tests/test_mq198.py`](../tests/test_mq198.py)|配对正确、缺答、分组和失败清单的合成测试。|
|[`reports/mq198_people/protocol.md`](../reports/mq198_people/protocol.md)|事前固定的抽样、主项和分析边界。|
|[`reports/mq198_people/README.md`](../reports/mq198_people/README.md)|结果和复算说明。|
|[`reports/mq198_people/support.json`](../reports/mq198_people/support.json)|生成，样本规模和重复检查。|
|[`reports/mq198_people/work.json`](../reports/mq198_people/work.json)|生成，检测、姿态和资源用量。|
|[`reports/mq198_people/lock.json`](../reports/mq198_people/lock.json)|生成，预测规模和 CPU 核对。|
|[`reports/mq198_people/results.json`](../reports/mq198_people/results.json)|生成，完整分组和个体汇总，不含原始图像。|
|[`reports/mq198_people/audit.json`](../reports/mq198_people/audit.json)|生成，独立复核记录。|
|[`reports/mq198_people/effects.svg`](../reports/mq198_people/effects.svg)|生成，双机位同时答对数与得失分解。|
|[`reports/mq198_people/next.md`](../reports/mq198_people/next.md)|计划，选人与关节的事后诊断、正式视频主项。|
|[`paper/human_spatial_v4/detected_people.md`](../paper/human_spatial_v4/detected_people.md)|论文材料，人体判断和相机判断的差异与局限。|
|[`docs/file_index_mq198.md`](file_index_mq198.md)|本文件，逐项导航。|
