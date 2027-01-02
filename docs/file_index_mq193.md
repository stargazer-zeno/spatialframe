# MQ193 · 文件索引

用途　定位本轮训练、核对及交接条目。脚本和测试的调用见[结果报告](../reports/mq193_joint/README.md)。下面各脚本和测试均为有效版本，JSON 与 SVG 为已生成聚合文件。

|文件|用途|
|---|---|
|[scripts/mq193_loss.py](../scripts/mq193_loss.py)|计算单图与同步目标、解析梯度及海森矩阵，并用牛顿法求解。|
|[scripts/mq193_fit.py](../scripts/mq193_fit.py)|按人留出训练独立、同步与错时分类器，封存参数和预测。|
|[scripts/mq193_check.py](../scripts/mq193_check.py)|使用 CPU 独立公式重算分差、收敛条件和训练目标。|
|[scripts/mq193_score.py](../scripts/mq193_score.py)|读取原回归和新预测，报告双端、人员与转移。|
|[scripts/mq193_audit.py](../scripts/mq193_audit.py)|独立复核 12 组分母、四模型的双端结果、转移及统计。|
|[scripts/mq193_plot.py](../scripts/mq193_plot.py)|从汇总数据绘制强反转组两项对照。|
|[tests/test_mq193_loss.py](../tests/test_mq193_loss.py)|合成特征、目标求导、极值、反转、错位和身份互斥测试。|
|[tests/test_mq193_scope.py](../tests/test_mq193_scope.py)|检验原距离分组和抽样边界。|
|[tests/test_mq193.py](../tests/test_mq193.py)|双端、零值、人员等权和错位梯度测试。|
|[reports/mq193_joint/protocol.md](../reports/mq193_joint/protocol.md)|拟合前冻结的损失、对照、分母及数值验收。|
|[reports/mq193_joint/README.md](../reports/mq193_joint/README.md)|结果、解释、命令和诊断。|
|[reports/mq193_joint/work.json](../reports/mq193_joint/work.json)|每折优化步和资源汇总。|
|[reports/mq193_joint/results.json](../reports/mq193_joint/results.json)|全部分组的绝对指标和相对效应。|
|[reports/mq193_joint/check.json](../reports/mq193_joint/check.json)|数值复核报告。|
|[reports/mq193_joint/audit.json](../reports/mq193_joint/audit.json)|分组与计分复核。|
|[reports/mq193_joint/effects.svg](../reports/mq193_joint/effects.svg)|主项宏平均与个人收益图。|
|[reports/mq193_joint/next.md](../reports/mq193_joint/next.md)|拟议的同步距离回归比较。|
|[paper/human_spatial_v4/joint_camera_loss.md](../paper/human_spatial_v4/joint_camera_loss.md)|方法论文的结果和边界。|
|[docs/file_index_mq193.md](../docs/file_index_mq193.md)|本轮文件与产物入口。|

数据与分组复用 [MQ180](../reports/mq180_frames/README.md) 已封存的 panel 及 fit。参见[本机进度](progress.md)顶部的 TASK-MQ193 与运行目录。fit/held.npz 保存每人留出参数和单图分差，fit/config.json 为运行配置，scored 和 replay 保留原始计分与重放，diagnosis.sh 与日志为评分后分差分析。保留命令、输入和代码指纹、退出码、测试、环境与收据。本轮使用投影训练表，不新增视频推理。MQ188 的归档和解码沿用各自运行目录。
