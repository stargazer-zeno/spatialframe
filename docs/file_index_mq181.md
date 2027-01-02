# MQ181 · 训练骨架迁移文件索引

用途　逐项定位已执行的冻结迁移检查。完整命令、环境和输入要求见[报告](../reports/mq181_transfer/README.md)。下列脚本、测试、方案与正文为本阶段使用文件，统计与图为生成件。

|文件|用途、输入与输出|
|---|---|
|[scripts/mq181_data.py](../scripts/mq181_data.py)|回放两批训练预测和深度，恢复指定姿态，单独输出八点特征。|
|[scripts/mq181_apply.py](../scripts/mq181_apply.py)|在一张卡应用 13 折冻结系数，保留单图和批量连续值。|
|[scripts/mq181_check.py](../scripts/mq181_check.py)|CPU 复算并封存 19 种判断和回退。|
|[scripts/mq181_stats.py](../scripts/mq181_stats.py)|按历史命中掩码评分，输出汇总和本机命中。|
|[scripts/mq181_audit.py](../scripts/mq181_audit.py)|反向取锚重算计分并独立复核组重抽。|
|[scripts/mq181_plot.py](../scripts/mq181_plot.py)|从汇总生成比较图。|
|[tests/test_mq181.py](../tests/test_mq181.py)|用 unittest 运行姿态、双视图、数值与回退测试。|
|[tests/test_mq181_stats.py](../tests/test_mq181_stats.py)|用 unittest 运行历史回放与组统计测试。|
|[reports/mq181_transfer/protocol.md](../reports/mq181_transfer/protocol.md)|盲预测前固定比较、分组及回退。|
|[reports/mq181_transfer/README.md](../reports/mq181_transfer/README.md)|本轮结果、限制及复算命令。|
|[reports/mq181_transfer/support.json](../reports/mq181_transfer/support.json)|输入支持与历史回放量，由 data 生成。|
|[reports/mq181_transfer/results.json](../reports/mq181_transfer/results.json)|两批分层命中和组比较，由 stats 生成。|
|[reports/mq181_transfer/recount.json](../reports/mq181_transfer/recount.json)|连续值误差、折间一致和计算成本，由 check 生成。|
|[reports/mq181_transfer/check.json](../reports/mq181_transfer/check.json)|交叉复算及共同支持分母，由 audit 生成。|
|[reports/mq181_transfer/effects.svg](../reports/mq181_transfer/effects.svg)|两种训练方式和相对旧系统的变化，由 plot 生成。|
|[reports/mq181_transfer/next.md](../reports/mq181_transfer/next.md)|下一阶段几何多解和双侧局部深度对照设计。|
|[paper/human_spatial_v4/pose_transfer.md](../paper/human_spatial_v4/pose_transfer.md)|论文开发稿，描述训练迁移和证据边界。|
|[docs/file_index_mq181.md](file_index_mq181.md)|本页，文件用途与状态。|
