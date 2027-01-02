# MQ187 · 多片段耦合误差文件索引

用途　定位本轮输入、推理、复核与可复现产物，运行方式见[报告](../reports/mq187_clips/README.md)。脚本、方案与文档为在用文件，统计与图为生成件。

|文件|输入、用途与输出|
|---|---|
|[scripts/mq187_video.py](../scripts/mq187_video.py)|按区间读取官方合包，核验连续分段和白名单，只将八个训练片段的两个机位交给解码器。|
|[scripts/mq187_data.py](../scripts/mq187_data.py)|从双视频和历史骨架核实 PTS、标定与投影，导出 RGB 摘要、二维位置和本机叠图。|
|[scripts/mq187_capture.py](../scripts/mq187_capture.py)|在一张 GPU 按段保存收据，顺序测量原图和反射，记录原分辨率深度图、焦距、分差与成本。|
|[scripts/mq187_check.py](../scripts/mq187_check.py)|CPU 从深度图复核方向，只用留人折，锁定校正分差。|
|[scripts/mq187_stats.py](../scripts/mq187_stats.py)|锁定后对接相机与骨架参考，汇总覆盖、误差、成对命中和对照。|
|[scripts/mq187_audit.py](../scripts/mq187_audit.py)|按原始标定和已封存的留人参数独立重算方向与集合计数。|
|[scripts/mq187_plot.py](../scripts/mq187_plot.py)|从汇总绘制稳定方向和联合判断图。|
|[tests/test_mq187.py](../tests/test_mq187.py)|用 unittest 核验白名单、分段缓存、时间、投影和反射。|
|[tests/test_mq187_stats.py](../tests/test_mq187_stats.py)|用 unittest 核验双错、共同覆盖、空组和逐段排除。|
|[reports/mq187_clips/protocol.md](../reports/mq187_clips/protocol.md)|冻结片段、时刻、双机位与评价规则。|
|[reports/mq187_clips/README.md](../reports/mq187_clips/README.md)|结果、证据边界和复算流程。|
|[reports/mq187_clips/support.json](../reports/mq187_clips/support.json)|data 汇总原生分辨率、采样与同步检查。|
|[reports/mq187_clips/results.json](../reports/mq187_clips/results.json)|stats 生成主测量和对照组统计。|
|[reports/mq187_clips/recount.json](../reports/mq187_clips/recount.json)|check 汇总复算误差、GPU 计时与峰值。|
|[reports/mq187_clips/check.json](../reports/mq187_clips/check.json)|audit 输出参考差范围与独立复算结果。|
|[reports/mq187_clips/effects.svg](../reports/mq187_clips/effects.svg)|plot 生成试算结果图。|
|[reports/mq187_clips/next.md](../reports/mq187_clips/next.md)|后续覆盖、计算预算与复用策略。|
|[paper/human_spatial_v4/coupled_errors.md](../paper/human_spatial_v4/coupled_errors.md)|英文论文中关于双侧测量和双机位正确率的段落。|
|[docs/file_index_mq187.md](file_index_mq187.md)|本轮文件索引。|
