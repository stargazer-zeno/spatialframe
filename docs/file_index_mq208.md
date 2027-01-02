# MQ208 文件索引

用途　为[跨片段复验](../reports/mq208_holdout/README.md)定位脚本、测试、汇总与论文段落。以下均为本阶段有效文件。脚本在项目根目录执行，参数与环境见报告。

| 路径 | 用途及输入输出 |
|---|---|
| [scripts/mq208_sample.py](../scripts/mq208_sample.py) | 用封存视频的时序信息生成 78 对样本与像素摘要，核对与早期短批的交集。 |
| [scripts/mq208_capture.py](../scripts/mq208_capture.py) | 由像素和人物检测、姿态权重生成自动框及关节，保存每张图的收据。 |
| [scripts/mq208_lock.py](../scripts/mq208_lock.py) | 使用两套自动选人规则和各折冻结参数生成两组源机位的五种预测及三机位对照，先锁定再评分。 |
| [scripts/mq208_stats.py](../scripts/mq208_stats.py) | 供评分导入。从两轴符号和位置共识计算分层、成对增减及不确定性。 |
| [scripts/mq208_score.py](../scripts/mq208_score.py) | 核对封存记录与历史回归，生成统计汇总、局部错误记录和位置状态。 |
| [scripts/mq208_audit.py](../scripts/mq208_audit.py) | 从原始框、方向分差与历史参考值独立核对采样、分配和得分，生成复算摘要。 |
| [scripts/mq208_plot.py](../scripts/mq208_plot.py) | 由统计汇总生成相机与参考系对照 SVG，无需模型。 |
| [tests/test_mq208_sample.py](../tests/test_mq208_sample.py) | unittest 检验新片段、时刻与像素去重。 |
| [tests/test_mq208_lock.py](../tests/test_mq208_lock.py) | unittest 检验缺失处理、双源输出、截距和设备前向。 |
| [tests/test_mq208.py](../tests/test_mq208.py) | unittest 检验分母、强组、空组、边界和按人重抽。 |
| [reports/mq208_holdout/protocol.md](../reports/mq208_holdout/protocol.md) | 取图前确定的问题、候选、对照、主项和统计规则。 |
| [reports/mq208_holdout/README.md](../reports/mq208_holdout/README.md) | 本阶段结果、对照、开销、解释边界与复现命令。 |
| [reports/mq208_holdout/support.json](../reports/mq208_holdout/support.json) | 采样数量、位置和历史重合数，由抽样脚本生成。 |
| [reports/mq208_holdout/work.json](../reports/mq208_holdout/work.json) | 姿态计算量与开销，由采集脚本生成。 |
| [reports/mq208_holdout/lock.json](../reports/mq208_holdout/lock.json) | 选人数量、回归开销及两种计算的差异，由锁定脚本生成。 |
| [reports/mq208_holdout/results.json](../reports/mq208_holdout/results.json) | 两种选人、各组模型和分配对照的评分汇总。 |
| [reports/mq208_holdout/audit.json](../reports/mq208_holdout/audit.json) | 独立核验计数与偏差。 |
| [reports/mq208_holdout/effects.svg](../reports/mq208_holdout/effects.svg) | 主比较和三机位分配的可视化。 |
| [reports/mq208_holdout/next.md](../reports/mq208_holdout/next.md) | 下一阶段实验建议，尚未执行。 |
| [paper/human_spatial_v4/frozen_transfer.md](../paper/human_spatial_v4/frozen_transfer.md) | 供方法论文使用的结果、推论与限制。 |
| [docs/file_index_mq208.md](../docs/file_index_mq208.md) | 本阶段文件导航。 |

运行目录内原始影像、逐人姿态、每题预测、失败记录、日志与可复算参数均留在本地。整轮重放还依赖 MQ188 媒体、MQ190、MQ198、MQ205 输入收据，MQ180、MQ197 与 MQ207 冻结参数、MQ184 参考值及本机检测与姿态权重。
