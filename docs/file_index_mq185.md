# MQ185 · 训练照片深度校正的文件索引

用途　查找本轮代码、结果与复现资料，命令见[报告](../reports/mq185_photo/README.md)。脚本、测试、方案与稿件为本轮使用文件，统计和图为生成件。

|文件|输入、用途与输出|
|---|---|
|[scripts/mq185_data.py](../scripts/mq185_data.py)|核对历史人物姿态和深度测量，分开封存观测与参数。|
|[scripts/mq185_apply.py](../scripts/mq185_apply.py)|GPU 分别按单题和批量执行 13 折冻结模型。|
|[scripts/mq185_check.py](../scripts/mq185_check.py)|CPU 独立重建连续值，复原各模型回退，盲封答案和改变数上限。|
|[scripts/mq185_stats.py](../scripts/mq185_stats.py)|对已封存预测回放历史二值命中，报告使用范围、配对变化和按组统计。|
|[scripts/mq185_audit.py](../scripts/mq185_audit.py)|反向取锚核对历史记录、使用范围、命中、交集与分组分析。|
|[scripts/mq185_plot.py](../scripts/mq185_plot.py)|将汇总转换为改对和误伤图。|
|[tests/test_mq185.py](../tests/test_mq185.py)|用 unittest 核验双侧方向、缺失、折内校正与回退。|
|[tests/test_mq185_stats.py](../tests/test_mq185_stats.py)|用 unittest 核验读出、配对、按组统计和历史回放。|
|[reports/mq185_photo/protocol.md](../reports/mq185_photo/protocol.md)|冻结比较范围、主指标和控制组。|
|[reports/mq185_photo/README.md](../reports/mq185_photo/README.md)|报告行为变化、边界和复算步骤。|
|[reports/mq185_photo/support.json](../reports/mq185_photo/support.json)|data 输出的两批照片可用情况。|
|[reports/mq185_photo/results.json](../reports/mq185_photo/results.json)|stats 输出的分组和共同覆盖统计。|
|[reports/mq185_photo/recount.json](../reports/mq185_photo/recount.json)|check 输出的单题复算误差、GPU 计时与预测分歧。|
|[reports/mq185_photo/check.json](../reports/mq185_photo/check.json)|audit 输出的二次核验覆盖范围。|
|[reports/mq185_photo/effects.svg](../reports/mq185_photo/effects.svg)|plot 输出的决策变化图。|
|[reports/mq185_photo/next.md](../reports/mq185_photo/next.md)|接入有三维参考的训练视频的下一轮设计。|
|[paper/human_spatial_v4/photo_transfer.md](../paper/human_spatial_v4/photo_transfer.md)|论文英文实验结果段落。|
|[docs/file_index_mq185.md](file_index_mq185.md)|本轮文件索引。|
