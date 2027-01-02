# MQ212 文件索引

用途　定位[问题组合与几何判断](../reports/mq212_queries/README.md)的源码、测试与生成产物。以下均为本轮有效文件，运行方法见报告。

| 路径 | 用途及输入输出 |
|---|---|
| [scripts/mq212_data.py](../scripts/mq212_data.py) | 从 MQ211 的训练骨架生成四种归一化距离，供训练、推理和参考计算。 |
| [scripts/mq212_train.py](../scripts/mq212_train.py) | 使用三机位输入拟合配对的共享查询模型，检查同初态和 MQ209 抽样顺序，保存检查点。 |
| [scripts/mq212_lock.py](../scripts/mq212_lock.py) | 由两种选人和两组末步预测生成十组四问答案，先核对旧踝再封存。 |
| [scripts/mq212_stats.py](../scripts/mq212_stats.py) | 由膝踝参考方向、预测和样本来源计算换侧与成对统计，供计分导入。 |
| [scripts/mq212_score.py](../scripts/mq212_score.py) | 由封存预测、原始骨架和标定复核方向、组别、参考输入及命中。 |
| [scripts/mq212_audit.py](../scripts/mq212_audit.py) | 用独立向量计算、题对统计和按人推断核对计分并出具摘要。 |
| [scripts/mq212_plot.py](../scripts/mq212_plot.py) | 由评分汇总生成两种部位、三种输入下的可视化。 |
| [tests/test_mq212_train.py](../tests/test_mq212_train.py) | unittest 验证查询顺序、梯度隔离、损失和检查点恢复。 |
| [tests/test_mq212_lock.py](../tests/test_mq212_lock.py) | unittest 验证输出分配、缺测、加减规则及无效轴。 |
| [tests/test_mq212.py](../tests/test_mq212.py) | unittest 验证换对与换反、八项全对、人员聚合及分母。 |
| [reports/mq212_queries/protocol.md](../reports/mq212_queries/protocol.md) | 训练前冻结的问题、监督内容、统计规则和预算。 |
| [reports/mq212_queries/README.md](../reports/mq212_queries/README.md) | 本轮结果、局限与复现命令。 |
| [reports/mq212_queries/work.json](../reports/mq212_queries/work.json) | 训练脚本生成的各折抽样、规模与开销。 |
| [reports/mq212_queries/lock.json](../reports/mq212_queries/lock.json) | 封存程序生成的覆盖、方法次序与耗时。 |
| [reports/mq212_queries/results.json](../reports/mq212_queries/results.json) | 计分得到的分部位、分机位、换侧和配对结果。 |
| [reports/mq212_queries/audit.json](../reports/mq212_queries/audit.json) | 独立复算的核对量与差异。 |
| [reports/mq212_queries/effects.svg](../reports/mq212_queries/effects.svg) | 脚本生成的跨部位比较与换侧拆分图。 |
| [reports/mq212_queries/next.md](../reports/mq212_queries/next.md) | 待执行的换侧与直接判别对照。 |
| [paper/human_spatial_v4/conditioned_queries.md](../paper/human_spatial_v4/conditioned_queries.md) | 供论文方法与实验章节使用的条件预测与几何对照。 |
| [docs/file_index_mq212.md](../docs/file_index_mq212.md) | 本轮文件导航。 |

原始骨架、逐图姿态与预测、模型权重、优化器及运行日志保留在本机。复算依赖 MQ81、172、180、209 和 211 的完整封存输入。
