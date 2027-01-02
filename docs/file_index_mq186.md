# MQ186 · 同步视频首片段文件索引

用途　定位本轮输入、推理、复核与可复现产物，运行方式见[报告](../reports/mq186_video/README.md)。脚本、方案与文档为在用文件，统计与图为生成件。

|文件|输入、用途与输出|
|---|---|
|[scripts/mq186_video.py](../scripts/mq186_video.py)|按区间读取官方合包，核验连续分段和白名单，只将首个训练片段的两个机位交给解码器。|
|[scripts/mq186_data.py](../scripts/mq186_data.py)|从双视频和历史骨架核实 PTS、标定与投影，导出 RGB 摘要、二维位置和本机叠图。|
|[scripts/mq186_capture.py](../scripts/mq186_capture.py)|在一张 GPU 顺序测量原图和反射，记录原分辨率深度图、焦距、分差与成本。|
|[scripts/mq186_check.py](../scripts/mq186_check.py)|CPU 从深度图复核方向，只用留人折，锁定校正分差。|
|[scripts/mq186_stats.py](../scripts/mq186_stats.py)|锁定后对接相机与骨架参考，汇总覆盖、误差、成对命中和对照。|
|[scripts/mq186_audit.py](../scripts/mq186_audit.py)|按原始标定和已封存的留人参数独立重算方向与集合计数。|
|[scripts/mq186_plot.py](../scripts/mq186_plot.py)|从汇总绘制稳定方向和联合判断图。|
|[tests/test_mq186.py](../tests/test_mq186.py)|用 unittest 核验白名单、分段缓存、时间、投影和反射。|
|[tests/test_mq186_stats.py](../tests/test_mq186_stats.py)|用 unittest 核验统计、未决、空组和窗口相交。|
|[reports/mq186_video/protocol.md](../reports/mq186_video/protocol.md)|冻结首段、时刻、双机位与评价规则。|
|[reports/mq186_video/README.md](../reports/mq186_video/README.md)|结果、证据边界和复算流程。|
|[reports/mq186_video/support.json](../reports/mq186_video/support.json)|data 汇总原生分辨率、采样与同步检查。|
|[reports/mq186_video/results.json](../reports/mq186_video/results.json)|stats 生成主测量和对照组统计。|
|[reports/mq186_video/recount.json](../reports/mq186_video/recount.json)|check 汇总复算误差、GPU 计时与峰值。|
|[reports/mq186_video/check.json](../reports/mq186_video/check.json)|audit 输出参考差范围与独立复算结果。|
|[reports/mq186_video/effects.svg](../reports/mq186_video/effects.svg)|plot 生成试算结果图。|
|[reports/mq186_video/next.md](../reports/mq186_video/next.md)|下轮连续片段预案、完整测量预算与恢复方式。|
|[paper/human_spatial_v4/video_depth.md](../paper/human_spatial_v4/video_depth.md)|英文论文中关于图像测量误差的试算段落。|
|[docs/file_index_mq186.md](file_index_mq186.md)|本轮文件索引。|
