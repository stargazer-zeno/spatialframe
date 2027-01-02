# MQ179 · 指定物体与遮挡实验

2027-01-02。先看[报告](../reports/mq179_noun/README.md)。本表只列公开文件。逐图读数、配对掩码、问题及图像、答案命中记录和环境日志保存在本机。

| 文件 | 用途 |
|---|---|
| [scripts/mq179_views.py](../scripts/mq179_views.py) | 构造原图、目标遮挡、平移对照及两种问法 |
| [scripts/mq179_roster.py](../scripts/mq179_roster.py) | 对齐既有图像、人物、手腕和候选区域，冻结配对 |
| [scripts/mq179_capture.py](../scripts/mq179_capture.py) | 单卡顺序采集新条件，记录前八张检查结果 |
| [scripts/mq179_readout.py](../scripts/mq179_readout.py) | 合并封存的原图读数，复核图文输入和成本 |
| [scripts/mq179_stats.py](../scripts/mq179_stats.py) | 分组计算原答案保留、改答、交互与区间 |
| [scripts/mq179_score.py](../scripts/mq179_score.py) | 在预测封存后读取旧命中掩码 |
| [scripts/mq179_audit.py](../scripts/mq179_audit.py) | 重绘并复核每格判断、统计和投入 |
| [scripts/mq179_plot.py](../scripts/mq179_plot.py) | 从公开汇总重建矢量图 |
| [tests/test_mq179.py](../tests/test_mq179.py) | 合成遮挡、轮换与输入检查 |
| [tests/test_mq179_stats.py](../tests/test_mq179_stats.py) | 零效应、极值、方向、平票和分组检查 |
| [reports/mq179_noun/protocol.md](../reports/mq179_noun/protocol.md) | 推理前固定的研究问题与判据 |
| [reports/mq179_noun/README.md](../reports/mq179_noun/README.md) | 结果与复现命令 |
| [reports/mq179_noun/coverage.json](../reports/mq179_noun/coverage.json) | 生成的配对支持、变动与计算开销 |
| [reports/mq179_noun/results.json](../reports/mq179_noun/results.json) | 生成的保留计数、检验和次要对照 |
| [reports/mq179_noun/check.json](../reports/mq179_noun/check.json) | 生成的复核范围 |
| [reports/mq179_noun/effects.svg](../reports/mq179_noun/effects.svg) | 生成的对照图 |
| [reports/mq179_noun/next.md](../reports/mq179_noun/next.md) | 后续设计与既有数据覆盖 |
| [paper/human_spatial_v4/noun.md](../paper/human_spatial_v4/noun.md) | 英文论文材料 |
| [docs/file_index_mq179.md](../docs/file_index_mq179.md) | 本页 |
