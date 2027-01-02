# MQ213 文件索引

用途　定位[部位变化与换侧分类](../reports/mq213_switch/README.md)的源码、测试与生成产物。以下均为本轮有效文件，运行方法见报告。

| 路径 | 用途及输入输出 |
|---|---|
| [scripts/mq213_data.py](../scripts/mq213_data.py) | 从 MQ212 的训练骨架生成两轴的反序与方向分类标签，供训练、推理和参考计算。 |
| [scripts/mq213_train.py](../scripts/mq213_train.py) | 使用三机位输入拟合配对的换侧与直接分类模型，检查同初态和 MQ209 抽样顺序，保存检查点。 |
| [scripts/mq213_lock.py](../scripts/mq213_lock.py) | 由两种选人和两组末步预测生成七组四问答案，先核对旧踝再封存。 |
| [scripts/mq213_stats.py](../scripts/mq213_stats.py) | 由膝踝参考方向、预测和样本来源计算换侧与成对统计，供计分导入。 |
| [scripts/mq213_score.py](../scripts/mq213_score.py) | 由封存预测、原始骨架和标定复核方向、组别、参考输入及命中。 |
| [scripts/mq213_audit.py](../scripts/mq213_audit.py) | 用独立向量计算、题对统计和按人推断核对计分，另做无标签镜像一致性诊断。 |
| [scripts/mq213_plot.py](../scripts/mq213_plot.py) | 由评分汇总生成中心框主对照和换侧图。 |
| [tests/test_mq213_train.py](../tests/test_mq213_train.py) | unittest 验证符号标签、梯度隔离、损失和检查点恢复。 |
| [tests/test_mq213_lock.py](../tests/test_mq213_lock.py) | unittest 验证输出分配、缺测、零值及历史对照。 |
| [tests/test_mq213.py](../tests/test_mq213.py) | unittest 验证换对与换反、八项全对、人员聚合及分母。 |
| [reports/mq213_switch/protocol.md](../reports/mq213_switch/protocol.md) | 训练前冻结的问题、监督内容、统计规则和预算。 |
| [reports/mq213_switch/README.md](../reports/mq213_switch/README.md) | 本轮结果、局限与复现命令。 |
| [reports/mq213_switch/work.json](../reports/mq213_switch/work.json) | 训练脚本生成的各折抽样、规模与开销。 |
| [reports/mq213_switch/lock.json](../reports/mq213_switch/lock.json) | 封存程序生成的覆盖、方法次序与耗时。 |
| [reports/mq213_switch/results.json](../reports/mq213_switch/results.json) | 计分得到的分部位、分机位、换侧和配对结果。 |
| [reports/mq213_switch/audit.json](../reports/mq213_switch/audit.json) | 独立复算的核对量与差异。 |
| [reports/mq213_switch/effects.svg](../reports/mq213_switch/effects.svg) | 脚本生成的跨部位比较与换侧拆分图。 |
| [reports/mq213_switch/next.md](../reports/mq213_switch/next.md) | 待执行的跨问题问答复核和视频评分安排。 |
| [paper/human_spatial_v4/switch_prediction.md](../paper/human_spatial_v4/switch_prediction.md) | 供论文方法与实验章节使用的换侧及跨问题正确性讨论。 |
| [docs/file_index_mq213.md](../docs/file_index_mq213.md) | 本轮文件导航。 |

原始骨架、逐图姿态与预测、模型权重、优化器及运行日志保留在本机。复算依赖 MQ81、172、180、209、211 和 212 的完整封存输入。
