# MQ206 文件索引

用途　从[实验报告](../reports/mq206_cameras/README.md)定位本轮实现、对照、验证与论文材料。下表为本阶段有效文件，命令与环境见报告。

| 路径 | 使用方式、输入与输出 |
|---|---|
| [scripts/mq206_fit.py](../scripts/mq206_fit.py) | 按人留出和三种训练机位组合，用 MQ180 骨架拟合相机模型，封存 MQ205 自动输入的预测与参数。 |
| [scripts/mq206_check.py](../scripts/mq206_check.py) | 评分调用。以原始矩重算 CPU 回归，核对历史与自动预测，输出误差摘要。 |
| [scripts/mq206_stats.py](../scripts/mq206_stats.py) | 评分调用。在每个机位单独分配输出，计算分组、成对增减和按人推断。 |
| [scripts/mq206_score.py](../scripts/mq206_score.py) | 接入锁定结果、训练参考值与历史投影，输出评价数组和统计汇总。 |
| [scripts/mq206_audit.py](../scripts/mq206_audit.py) | 独立核对机位分配、符号、分层和按人推断，输出复算记录。 |
| [scripts/mq206_plot.py](../scripts/mq206_plot.py) | 从统计汇总生成 SVG，使用标准库。 |
| [tests/test_mq206_fit.py](../tests/test_mq206_fit.py) | unittest 合成测试，检查切分、缩放和岭系数。 |
| [tests/test_mq206.py](../tests/test_mq206.py) | unittest 合成测试，检查 CPU 求解、视角分配和配对计分。 |
| [reports/mq206_cameras/protocol.md](../reports/mq206_cameras/protocol.md) | 拟合前固定的实验规则与结论边界。 |
| [reports/mq206_cameras/README.md](../reports/mq206_cameras/README.md) | 结果、对照、复现命令及补充失败检查。 |
| [reports/mq206_cameras/work.json](../reports/mq206_cameras/work.json) | 拟合生成的折规模、时间与显存。 |
| [reports/mq206_cameras/results.json](../reports/mq206_cameras/results.json) | 评分生成的主项、分组和复核误差。 |
| [reports/mq206_cameras/audit.json](../reports/mq206_cameras/audit.json) | 独立核验的计数和偏差。 |
| [reports/mq206_cameras/effects.svg](../reports/mq206_cameras/effects.svg) | 训练分布与相机反转示意图，由绘图脚本生成。 |
| [reports/mq206_cameras/next.md](../reports/mq206_cameras/next.md) | 下一轮视角导数监督方案，尚未运行。 |
| [paper/human_spatial_v4/camera_transfer.md](../paper/human_spatial_v4/camera_transfer.md) | 供论文使用的现象和解释边界。 |
| [docs/file_index_mq206.md](../docs/file_index_mq206.md) | 本阶段文件导航。 |

原始训练资产、旧运行、参数、逐项预测、评价数组和原始日志均保存在本地。复算依赖 MQ180 和 MQ205 封存目录。仅重绘汇总图不需要这些资产。
