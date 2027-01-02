# MQ194 · 文件索引

用途　定位本轮训练、核对及交接条目。脚本和测试的调用见[结果报告](../reports/mq194_shape/README.md)。下面各脚本和测试均为有效版本，JSON 与 SVG 为已生成聚合文件。

|文件|用途|
|---|---|
|[scripts/mq194_loss.py](../scripts/mq194_loss.py)|按距离构造三视图矩阵及错时对照，联合求解含截距的正规方程。|
|[scripts/mq194_fit.py](../scripts/mq194_fit.py)|按人留出训练六组同容量距离回归器，封存参数和预测。|
|[scripts/mq194_check.py](../scripts/mq194_check.py)|使用 CPU 独立公式重算分差、原回归、梯度和训练目标。|
|[scripts/mq194_score.py](../scripts/mq194_score.py)|读取原回归和新预测，报告双端、人员、转移及误差分量。|
|[scripts/mq194_audit.py](../scripts/mq194_audit.py)|独立复核 12 组分母、六种方法的双端结果、分量及 108 项差异。|
|[scripts/mq194_plot.py](../scripts/mq194_plot.py)|从汇总数据绘制反转与同序同时比较的区间图。|
|[tests/test_mq194_loss.py](../tests/test_mq194_loss.py)|用合成数据检验投影、特征值、缩放、退化和置换。|
|[tests/test_mq194_scope.py](../tests/test_mq194_scope.py)|检查白化求解、截距、错时输入和留出人互斥。|
|[tests/test_mq194.py](../tests/test_mq194.py)|分量、双错、人员等权和梯度数值测试。|
|[reports/mq194_shape/protocol.md](../reports/mq194_shape/protocol.md)|拟合前冻结的损失、对照、分母及数值验收。|
|[reports/mq194_shape/README.md](../reports/mq194_shape/README.md)|结果、解释、命令和诊断。|
|[reports/mq194_shape/work.json](../reports/mq194_shape/work.json)|每折目标、截距、梯度与资源汇总。|
|[reports/mq194_shape/results.json](../reports/mq194_shape/results.json)|全部分组的绝对指标和相对效应。|
|[reports/mq194_shape/check.json](../reports/mq194_shape/check.json)|数值复核报告。|
|[reports/mq194_shape/audit.json](../reports/mq194_shape/audit.json)|分组与计分复核。|
|[reports/mq194_shape/effects.svg](../reports/mq194_shape/effects.svg)|按人平均和逐人变化图。|
|[reports/mq194_shape/next.md](../reports/mq194_shape/next.md)|拟议的真实场景诊断。|
|[paper/human_spatial_v4/view_depth_shape.md](../paper/human_spatial_v4/view_depth_shape.md)|方法论文的结果和边界。|
|[docs/file_index_mq194.md](../docs/file_index_mq194.md)|本轮文件与产物入口。|

数据与分组复用 [MQ180](../reports/mq180_frames/README.md) 已封存的 panel 及 fit。参见[本机进度](progress.md)顶部的 TASK-MQ194 与运行目录。fit/held.npz 保存每人留出参数和单图分差，fit/config.json 为运行配置，scored 和 replay 保留原始计分与重放，diagnosis.sh 与日志为评分后分差分析。保留命令、输入和代码指纹、退出码、测试、环境与收据。本轮使用投影训练表，不新增视频推理。MQ188 的归档和解码沿用各自运行目录。
