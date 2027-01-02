# MQ210 文件索引

用途　定位[冻结迁移](../reports/mq210_transfer/README.md)使用的输入、输出和复现入口。以下为当前有效文件。脚本从项目根目录运行，命令见报告。

| 路径 | 用途及输入输出 |
|---|---|
| [scripts/mq210_apply.py](../scripts/mq210_apply.py) | 从 MQ181 封存二维特征和 MQ209 末步权重得到逐图、批量的关节与方向预测。 |
| [scripts/mq210_check.py](../scripts/mq210_check.py) | 用 CPU 重建预测，校验历史姿态、身体侧别与题意，锁定预测、原答回退和改答上界。 |
| [scripts/mq210_score.py](../scripts/mq210_score.py) | 按历史训练命中记录复算每题对错，生成主比较、分组和整批汇总。 |
| [scripts/mq210_audit.py](../scripts/mq210_audit.py) | 从原始预测与后序历史回答独立复核计算、组别、落票、命中及区间。 |
| [scripts/mq210_diagnose.py](../scripts/mq210_diagnose.py) | 从已封存预测与计分拆解折内变化、两种判断的共同失败与组重叠。 |
| [scripts/mq210_plot.py](../scripts/mq210_plot.py) | 从计分和诊断结果生成迁移与分歧图。 |
| [tests/test_mq210_check.py](../tests/test_mq210_check.py) | unittest 测方向有效性、折均值、极性、历史回退和跨设备核对。 |
| [tests/test_mq210.py](../tests/test_mq210.py) | unittest 测历史回放、一致与冲突分组、整组重抽及未替换行。 |
| [reports/mq210_transfer/protocol.md](../reports/mq210_transfer/protocol.md) | 推理前冻结的题目范围、主要对照和推断规则。 |
| [reports/mq210_transfer/README.md](../reports/mq210_transfer/README.md) | 本轮结果、限制与复现命令。 |
| [reports/mq210_transfer/work.json](../reports/mq210_transfer/work.json) | GPU 推理生成的速度、规模及逐图与批量偏差。 |
| [reports/mq210_transfer/recount.json](../reports/mq210_transfer/recount.json) | 计分前由 CPU 核验步骤生成的分歧和改答数。 |
| [reports/mq210_transfer/results.json](../reports/mq210_transfer/results.json) | 按题与关联组计算的得分和配对统计。 |
| [reports/mq210_transfer/audit.json](../reports/mq210_transfer/audit.json) | 独立复核得到的题数、区间及记录数量。 |
| [reports/mq210_transfer/diagnostic.json](../reports/mq210_transfer/diagnostic.json) | 事后解释使用的共同失败、变化和重合组数。 |
| [reports/mq210_transfer/effects.svg](../reports/mq210_transfer/effects.svg) | 全图和框内迁移结果、两种参考系的命中分解。 |
| [reports/mq210_transfer/next.md](../reports/mq210_transfer/next.md) | 下一轮未执行的跨部位问题与对照。 |
| [paper/human_spatial_v4/pose_to_answers.md](../paper/human_spatial_v4/pose_to_answers.md) | 方法论文的照片迁移结果和适用范围。 |
| [docs/file_index_mq210.md](../docs/file_index_mq210.md) | 本轮文件导航。 |

原始照片、逐题姿态与命中、权重和日志保留在本机。复算依赖 MQ173、174 的历史训练预测与计分，MQ181 输入归档和 MQ209 的 13 折权重。
