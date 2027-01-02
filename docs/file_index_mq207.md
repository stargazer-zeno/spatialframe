# MQ207 文件索引

用途　从[实验报告](../reports/mq207_tangent/README.md)定位本轮实现、对照、验证与论文材料。下表为本阶段有效文件，命令与环境见报告。

| 路径 | 使用方式、输入与输出 |
|---|---|
| [scripts/mq207_geometry.py](../scripts/mq207_geometry.py) | 拟合调用。旋转源相机坐标，计算归一化投影、解析导数、差分及每人每机的正规方程矩。 |
| [scripts/mq207_fit.py](../scripts/mq207_fit.py) | 用 MQ81、MQ172 三维骨架，按人留出和两组机位拟合五种相机模型，封存 MQ205 自动输入的预测与参数。 |
| [scripts/mq207_check.py](../scripts/mq207_check.py) | 评分调用。以原始矩重算 CPU 回归，核对历史与自动预测，输出误差摘要。 |
| [scripts/mq207_stats.py](../scripts/mq207_stats.py) | 评分调用。在每个机位单独分配输出，计算分组、成对增减和按人推断。 |
| [scripts/mq207_score.py](../scripts/mq207_score.py) | 接入锁定结果、训练参考值与历史投影，输出评价数组和统计汇总。 |
| [scripts/mq207_audit.py](../scripts/mq207_audit.py) | 独立核对机位分配、符号、分层和按人推断，输出复算记录。 |
| [scripts/mq207_plot.py](../scripts/mq207_plot.py) | 从统计汇总生成 SVG，使用标准库。 |
| [tests/test_mq207_fit.py](../tests/test_mq207_fit.py) | unittest 合成测试，检查人和视角切分、导数、退化投影和回归。 |
| [tests/test_mq207.py](../tests/test_mq207.py) | unittest 合成测试，检查 CPU 求解、视角分配和配对计分。 |
| [reports/mq207_tangent/protocol.md](../reports/mq207_tangent/protocol.md) | 拟合前固定的实验规则与结论边界。 |
| [reports/mq207_tangent/README.md](../reports/mq207_tangent/README.md) | 结果、对照、复现命令及补充失败检查。 |
| [reports/mq207_tangent/work.json](../reports/mq207_tangent/work.json) | 拟合生成的折规模、时间与显存。 |
| [reports/mq207_tangent/results.json](../reports/mq207_tangent/results.json) | 评分生成的主项、分组和复核误差。 |
| [reports/mq207_tangent/audit.json](../reports/mq207_tangent/audit.json) | 独立核验的计数和偏差。 |
| [reports/mq207_tangent/effects.svg](../reports/mq207_tangent/effects.svg) | 五种方法的全体和反转、同序结果图，由绘图脚本生成。 |
| [reports/mq207_tangent/next.md](../reports/mq207_tangent/next.md) | 下一轮冻结模型的互斥片段验证方案，尚未运行。 |
| [paper/human_spatial_v4/view_derivatives.md](../paper/human_spatial_v4/view_derivatives.md) | 供论文使用的现象和解释边界。 |
| [docs/file_index_mq207.md](../docs/file_index_mq207.md) | 本阶段文件导航。 |

原始训练资产、旧运行、参数、逐项预测、评价数组和原始日志均保存在本地。复算依赖 MQ81、MQ172、MQ180、MQ205 和 MQ206 封存目录。仅重绘汇总图不需要这些资产。
