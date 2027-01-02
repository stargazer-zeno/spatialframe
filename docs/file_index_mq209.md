# MQ209 文件索引

用途　定位[三维关节与直接预测比较](../reports/mq209_lifting/README.md)的代码、测试和产物。下表均为本阶段有效文件。脚本在项目根目录运行，参数和环境见报告。

| 路径 | 用途及输入输出 |
|---|---|
| [scripts/mq209_data.py](../scripts/mq209_data.py) | 供训练和评估导入。由骨架和标定生成三维目标、二维输入与两种方向。 |
| [scripts/mq209_train.py](../scripts/mq209_train.py) | 读取三机位观测，按人留出训练两种网络，输出检查点和训练摘要。 |
| [scripts/mq209_lock.py](../scripts/mq209_lock.py) | 输入三批自动姿态和冻结模型，封存两种选人下的关节与连续输出。 |
| [scripts/mq209_stats.py](../scripts/mq209_stats.py) | 供计分脚本导入。由预测及参考方向计算配对变化、按人推断和替换实验。 |
| [scripts/mq209_score.py](../scripts/mq209_score.py) | 核验原始观测、留人抽样和自动输出，产生主结果及分组诊断。 |
| [scripts/mq209_audit.py](../scripts/mq209_audit.py) | 从锁定的预测和原始参考值独立复算方向、计数和统计比较。 |
| [scripts/mq209_plot.py](../scripts/mq209_plot.py) | 将汇总转换为方法与替换实验 SVG。 |
| [tests/test_mq209_train.py](../tests/test_mq209_train.py) | unittest 核验关节、训练目标、抽样及续训。 |
| [tests/test_mq209_lock.py](../tests/test_mq209_lock.py) | unittest 核验输入选择、输出顺序与不可用处理。 |
| [tests/test_mq209.py](../tests/test_mq209.py) | unittest 核验配对计数、区间与替换。 |
| [reports/mq209_lifting/protocol.md](../reports/mq209_lifting/protocol.md) | 训练前固定问题、对照、训练和评分规则。 |
| [reports/mq209_lifting/README.md](../reports/mq209_lifting/README.md) | 结果、限制、复现命令与证据导航。 |
| [reports/mq209_lifting/work.json](../reports/mq209_lifting/work.json) | 训练脚本生成的各折规模、抽样及开销。 |
| [reports/mq209_lifting/lock.json](../reports/mq209_lifting/lock.json) | 封存脚本生成的选人计数与推理开销。 |
| [reports/mq209_lifting/results.json](../reports/mq209_lifting/results.json) | 计分生成的各批、各组和按人比较。 |
| [reports/mq209_lifting/audit.json](../reports/mq209_lifting/audit.json) | 核验脚本生成的核对量和差异数。 |
| [reports/mq209_lifting/effects.svg](../reports/mq209_lifting/effects.svg) | 绘图脚本生成的主要结果与替换对照图。 |
| [reports/mq209_lifting/next.md](../reports/mq209_lifting/next.md) | 后续冻结模型迁移方案，尚未执行。 |
| [paper/human_spatial_v4/lifted_pose.md](../paper/human_spatial_v4/lifted_pose.md) | 方法论文中的实验描述、结果与限制。 |
| [docs/file_index_mq209.md](../docs/file_index_mq209.md) | 本阶段文件导航。 |

原始骨架、逐图输出、检查点与运行记录只保存在本机。重放所需输入包括 MQ81、172 的骨架与相机，MQ180、197 的参数，MQ198、205、208 的自动姿态与参考值，以及本轮冻结参数。
