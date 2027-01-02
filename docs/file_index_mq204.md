# MQ204 文件索引

用途　从[实验报告](../reports/mq204_masks/README.md)定位实现、汇总和论文材料。脚本均在项目根目录运行，具体参数和环境见报告。除特别说明外均为本阶段有效文件。

| 路径 | 用途及输入输出 |
|---|---|
| [scripts/mq204_mask.py](../scripts/mq204_mask.py) | 供采集与锁定调用。由八点和裁剪边界输出四类等面积遮挡及摘要。 |
| [scripts/mq204_capture.py](../scripts/mq204_capture.py) | 从封存媒体、候选池和权重收据生成 CLIP 编码与遮挡记录。 |
| [scripts/mq204_lock.py](../scripts/mq204_lock.py) | 按原始和遮挡分数输出七路选择及锁定方向。 |
| [scripts/mq204_stats.py](../scripts/mq204_stats.py) | 供评分导入。计算同图分差和按人的配对统计。 |
| [scripts/mq204_score.py](../scripts/mq204_score.py) | 核验选择封存后，读取位置与方向参考并输出汇总和私有评价数组。 |
| [scripts/mq204_audit.py](../scripts/mq204_audit.py) | 由候选、图文分数和评分收据独立复算，输出核验摘要。 |
| [scripts/mq204_plot.py](../scripts/mq204_plot.py) | 由评分汇总生成 SVG，使用标准库。 |
| [tests/test_mq204_mask.py](../tests/test_mq204_mask.py) | unittest 合成测试，检查距离、补边、随机性与历史裁剪核对。 |
| [tests/test_mq204.py](../tests/test_mq204.py) | unittest 合成测试，检查符号、索引、并列、对手及权重。 |
| [reports/mq204_masks/protocol.md](../reports/mq204_masks/protocol.md) | 实验前固定的输入、遮挡面积、主项和解释范围。 |
| [reports/mq204_masks/README.md](../reports/mq204_masks/README.md) | 本阶段结果、对照、计算成本与复现命令。 |
| [reports/mq204_masks/work.json](../reports/mq204_masks/work.json) | 采集生成的开销与编码数。 |
| [reports/mq204_masks/lock.json](../reports/mq204_masks/lock.json) | 锁定生成的面积、可测性与并列数。 |
| [reports/mq204_masks/results.json](../reports/mq204_masks/results.json) | 评分生成的分差与配对统计。 |
| [reports/mq204_masks/audit.json](../reports/mq204_masks/audit.json) | 独立复核生成的核对计数。 |
| [reports/mq204_masks/effects.svg](../reports/mq204_masks/effects.svg) | 绘图脚本生成的主比较。 |
| [reports/mq204_masks/next.md](../reports/mq204_masks/next.md) | 下一阶段双参考系干预计划，尚未执行。 |
| [paper/human_spatial_v4/occlusion_evidence.md](../paper/human_spatial_v4/occlusion_evidence.md) | 供论文使用的结果与边界。 |
| [docs/file_index_mq204.md](../docs/file_index_mq204.md) | 本阶段文件用途与导航。 |

运行目录中的原始图像及逐候选记录留在本地。重新推理需要 MQ188 媒体、MQ198 姿态和判定、MQ200 原始分数和模型收据、MQ203 选择以及指定的 CLIP 权重。
