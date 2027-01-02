# MQ184 · 含噪局部深度训练的文件索引

用途　查找本轮代码、结果和复现资料。命令见[报告](../reports/mq184_noise/README.md)。脚本、测试、方案和正文在用，汇总与图为生成件。

|文件|输入、用途与输出|
|---|---|
|[scripts/mq184_data.py](../scripts/mq184_data.py)|对齐既有训练骨架、机位与冻结参数，分离训练数据和评估分组。|
|[scripts/mq184_fit.py](../scripts/mq184_fit.py)|逐人留出，在单卡上求干净训练与含噪训练的校正系数。|
|[scripts/mq184_check.py](../scripts/mq184_check.py)|CPU 按观测状态重算参数与预测。|
|[scripts/mq184_stats.py](../scripts/mq184_stats.py)|同一噪声下比较九种方法的期望命中及改对和误伤。|
|[scripts/mq184_audit.py](../scripts/mq184_audit.py)|直接枚举两端 81 个状态，复核配对统计和重抽。|
|[scripts/mq184_plot.py](../scripts/mq184_plot.py)|从汇总生成 SVG，展示反转组与同序组的差异。|
|[tests/test_mq184.py](../tests/test_mq184.py)|用 unittest 验证特征、折、解与噪声极限。|
|[tests/test_mq184_stats.py](../tests/test_mq184_stats.py)|用 unittest 验证联合事件、概率和按人统计。|
|[reports/mq184_noise/protocol.md](../reports/mq184_noise/protocol.md)|固定假设、唯一主比较与控制组。|
|[reports/mq184_noise/README.md](../reports/mq184_noise/README.md)|报告结果、解释限制和复算命令。|
|[reports/mq184_noise/support.json](../reports/mq184_noise/support.json)|data 汇总三机位样本、覆盖和错时变化。|
|[reports/mq184_noise/results.json](../reports/mq184_noise/results.json)|stats 生成各情景的期望命中及主项逐人差。|
|[reports/mq184_noise/recount.json](../reports/mq184_noise/recount.json)|check 汇总 CPU 复算差异和 GPU 开销。|
|[reports/mq184_noise/check.json](../reports/mq184_noise/check.json)|audit 汇总独立统计核验。|
|[reports/mq184_noise/effects.svg](../reports/mq184_noise/effects.svg)|plot 生成主比较图。|
|[reports/mq184_noise/next.md](../reports/mq184_noise/next.md)|后续真实训练照片对照设计。|
|[paper/human_spatial_v4/noisy_signs.md](../paper/human_spatial_v4/noisy_signs.md)|方法论文英文结果段落。|
|[docs/file_index_mq184.md](file_index_mq184.md)|本轮文件与用途清单。|
