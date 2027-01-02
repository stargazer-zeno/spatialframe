# MQ177 文件索引

2027-01-02。按[实验报告](../reports/mq177_interaction/README.md)的顺序调用下列文件。模型权重、逐题预测、图像与供题关系保留在本机。使用本索引区分已运行对照和待执行迁移。

| 文件 | 类型 | 用途及输入输出 |
|---|---|---|
| [scripts/mq177_views.py](../scripts/mq177_views.py) | 在用 | 在原位和移位图像上交叉原问与供题，核对指纹及轮换顺序 |
| [scripts/mq177_roster.py](../scripts/mq177_roster.py) | 在用 | 核对供题全图、平移量、MQ176 旧票和图像，生成无答案请求和题序 |
| [scripts/mq177_capture.py](../scripts/mq177_capture.py) | 在用 | 在一张卡顺序推理，保存原始词元分数、耗时、显存及前八题自检 |
| [scripts/mq177_readout.py](../scripts/mq177_readout.py) | 在用 | 合并封存的原位原问与三组新响应，输出四格票、费用和无答案诊断 |
| [scripts/mq177_stats.py](../scripts/mq177_stats.py) | 在用 | 从冻结的命中结果计算交互、按组重抽与整组留出 |
| [scripts/mq177_score.py](../scripts/mq177_score.py) | 在用 | 按 MQ176 历史训练命中掩码计算各格统计和分部位结果 |
| [scripts/mq177_audit.py](../scripts/mq177_audit.py) | 在用 | 还原图像、提示和判断，按另一款模型的命中掩码复算配对统计 |
| [scripts/mq177_plot.py](../scripts/mq177_plot.py) | 在用 | 从公开汇总绘制四格命中差和主交互的区间 |
| [tests/test_mq177.py](../tests/test_mq177.py) | 测试 | 用合成输入检查图文交叉、调度与显存共享判断 |
| [tests/test_mq177_stats.py](../tests/test_mq177_stats.py) | 测试 | 用合成得分验证分差、分组分母、符号翻转与平票 |
| [reports/mq177_interaction/protocol.md](../reports/mq177_interaction/protocol.md) | 文档 | 事前明确主比较、分母、执行顺序与局限 |
| [reports/mq177_interaction/README.md](../reports/mq177_interaction/README.md) | 文档 | 阅读结论、全部证据入口与复现命令 |
| [reports/mq177_interaction/coverage.json](../reports/mq177_interaction/coverage.json) | 生成 | 由 readout 输出成本和不使用答案的变化计数 |
| [reports/mq177_interaction/results.json](../reports/mq177_interaction/results.json) | 生成 | 由 score 输出原题命中、对照、分差、交互和区间 |
| [reports/mq177_interaction/check.json](../reports/mq177_interaction/check.json) | 生成 | 由 audit 输出逐题复算与统计覆盖摘要 |
| [reports/mq177_interaction/effects.svg](../reports/mq177_interaction/effects.svg) | 生成 | 由 plot 生成的对照图 |
| [reports/mq177_interaction/next.md](../reports/mq177_interaction/next.md) | 文档 | HICO 训练侧的跨来源检验计划 |
| [paper/human_spatial_v4/interaction.md](../paper/human_spatial_v4/interaction.md) | 文档 | 英文论文中的机制分析工作稿 |
| [docs/file_index_mq177.md](../docs/file_index_mq177.md) | 文档 | 本次公开材料与调用关系 |
