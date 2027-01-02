# MQ211 文件索引

用途　定位[膝踝关系迁移](../reports/mq211_joint/README.md)的源码、测试与生成产物。以下均为本轮有效文件，运行方法见报告。

| 路径 | 用途及输入输出 |
|---|---|
| [scripts/mq211_data.py](../scripts/mq211_data.py) | 从 MQ209 的训练骨架生成归一化膝间有符号距离，供训练、推理和参考计算。 |
| [scripts/mq211_train.py](../scripts/mq211_train.py) | 使用三机位输入拟合两组膝距离模型，检查初态及抽样与 MQ209 配对，保存检查点。 |
| [scripts/mq211_lock.py](../scripts/mq211_lock.py) | 由两种选人和两组末步预测生成六种膝答案，先核对旧踝再封存。 |
| [scripts/mq211_stats.py](../scripts/mq211_stats.py) | 由膝踝参考方向、预测和样本来源计算换侧与成对统计，供计分导入。 |
| [scripts/mq211_score.py](../scripts/mq211_score.py) | 由封存预测、原始骨架和标定复核方向、组别、参考输入及命中。 |
| [scripts/mq211_audit.py](../scripts/mq211_audit.py) | 用独立向量计算、题对统计和按人推断核对计分并出具摘要。 |
| [scripts/mq211_plot.py](../scripts/mq211_plot.py) | 由评分汇总生成两种部位、三种输入下的可视化。 |
| [tests/test_mq211_train.py](../tests/test_mq211_train.py) | unittest 验证关节顺序、退化轴、方向及身份标识。 |
| [tests/test_mq211_lock.py](../tests/test_mq211_lock.py) | unittest 验证输出分配、缺测、零距离及无效轴。 |
| [tests/test_mq211.py](../tests/test_mq211.py) | unittest 验证换对与换反、八项全对、人员聚合及分母。 |
| [reports/mq211_joint/protocol.md](../reports/mq211_joint/protocol.md) | 训练前冻结的问题、监督内容、统计规则和预算。 |
| [reports/mq211_joint/README.md](../reports/mq211_joint/README.md) | 本轮结果、局限与复现命令。 |
| [reports/mq211_joint/work.json](../reports/mq211_joint/work.json) | 训练脚本生成的各折抽样、规模与开销。 |
| [reports/mq211_joint/lock.json](../reports/mq211_joint/lock.json) | 封存程序生成的覆盖、方法次序与耗时。 |
| [reports/mq211_joint/results.json](../reports/mq211_joint/results.json) | 计分得到的分部位、分机位、换侧和配对结果。 |
| [reports/mq211_joint/audit.json](../reports/mq211_joint/audit.json) | 独立复算的核对量与差异。 |
| [reports/mq211_joint/effects.svg](../reports/mq211_joint/effects.svg) | 脚本生成的跨部位比较与换侧拆分图。 |
| [reports/mq211_joint/next.md](../reports/mq211_joint/next.md) | 待执行的关系组合留出试验。 |
| [paper/human_spatial_v4/joint_queries.md](../paper/human_spatial_v4/joint_queries.md) | 供论文方法与实验章节使用的跨部位说明。 |
| [docs/file_index_mq211.md](../docs/file_index_mq211.md) | 本轮文件导航。 |

原始骨架、逐图姿态与预测、模型权重、优化器及运行日志保留在本机。复算依赖 MQ81、172、180 和 MQ209 的完整封存输入。
