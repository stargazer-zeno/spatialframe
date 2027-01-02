# MQ183 · 真实训练照片的局部深度符号索引

用途　按文件定位本轮测量、验证和后续工作。命令及输入要求见[报告](../reports/mq183_signs/README.md)。脚本、测试、方案与正文为本轮使用文件，统计与图为生成件。

|文件|输入、用途与输出|
|---|---|
|[scripts/mq183_data.py](../scripts/mq183_data.py)|从既有深度图和指定姿态提取方窗，分开保存顺序和分组。|
|[scripts/mq183_measure.py](../scripts/mq183_measure.py)|用单卡计算窗口中位数、四类连续值与方向。|
|[scripts/mq183_check.py](../scripts/mq183_check.py)|CPU 从原始深度栅格反向取列，核对历史方向和所有测量。|
|[scripts/mq183_stats.py](../scripts/mq183_stats.py)|按主窗和敏感性配置汇总覆盖、取点变化、偏向对照与区间。|
|[scripts/mq183_audit.py](../scripts/mq183_audit.py)|从有序符号和组重抽次数独立复核统计。|
|[scripts/mq183_plot.py](../scripts/mq183_plot.py)|从汇总绘制稳定性及窗口影响图。|
|[tests/test_mq183.py](../tests/test_mq183.py)|用 unittest 检查中位数、窗口、反射和缺测。|
|[tests/test_mq183_stats.py](../tests/test_mq183_stats.py)|用 unittest 检查负控、跨组、覆盖及区间。|
|[reports/mq183_signs/protocol.md](../reports/mq183_signs/protocol.md)|固定窗口、方向和主指标。|
|[reports/mq183_signs/README.md](../reports/mq183_signs/README.md)|结果、边界与复算步骤。|
|[reports/mq183_signs/support.json](../reports/mq183_signs/support.json)|data 生成的窗口与范围汇总。|
|[reports/mq183_signs/results.json](../reports/mq183_signs/results.json)|stats 生成的各分层与对照统计。|
|[reports/mq183_signs/recount.json](../reports/mq183_signs/recount.json)|check 生成的 CPU 独立核验及 GPU 开销。|
|[reports/mq183_signs/check.json](../reports/mq183_signs/check.json)|audit 生成的统计复核摘要。|
|[reports/mq183_signs/effects.svg](../reports/mq183_signs/effects.svg)|plot 生成的主结果图。|
|[reports/mq183_signs/next.md](../reports/mq183_signs/next.md)|下一轮噪声和缺测训练设计。|
|[paper/human_spatial_v4/local_signs.md](../paper/human_spatial_v4/local_signs.md)|论文方法篇的英文测量段落。|
|[docs/file_index_mq183.md](file_index_mq183.md)|本轮文件索引。|
