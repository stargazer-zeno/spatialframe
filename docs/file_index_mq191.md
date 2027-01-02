# MQ191 · 文件索引

用途　定位本轮可复算文件及外部输入。见[结果与运行方法](../reports/mq191_factors/README.md)。本轮七个脚本各自的输入及调用方式见文件头。

|文件|用途|
|---|---|
|[scripts/mq191_input.py](../scripts/mq191_input.py)|校验两套输入及冻结响应表，重建主窗、半窗和三位开关。|
|[scripts/mq191_apply.py](../scripts/mq191_apply.py)|按留出人单卡重算连续分差，隔离目标，核对两端。|
|[scripts/mq191_stats.py](../scripts/mq191_stats.py)|计算配对指标、六种排列的逐时刻贡献和控制组。|
|[scripts/mq191_score.py](../scripts/mq191_score.py)|封存后连接参考方向与选人代理，输出计分收据。|
|[scripts/mq191_audit.py](../scripts/mq191_audit.py)|按标量规则和子集权重独立复算。|
|[scripts/mq191_reference.py](../scripts/mq191_reference.py)|从 MQ188 原收据重建参考路线，支持从有摘要的中间记录恢复。|
|[scripts/mq191_plot.py](../scripts/mq191_plot.py)|由汇总生成固定共同位置的对照图。|
|[tests/test_mq191.py](../tests/test_mq191.py)|覆盖三值域、开关、退化输入、基线、空组与按人等权。|
|[reports/mq191_factors/protocol.md](../reports/mq191_factors/protocol.md)|事前冻结的分解和解释约束。|
|[reports/mq191_factors/README.md](../reports/mq191_factors/README.md)|主结果、异常、复算命令与局限。|
|[reports/mq191_factors/support.json](../reports/mq191_factors/support.json)|窗口半径、有效性和每一组合的读数数目。|
|[reports/mq191_factors/results.json](../reports/mq191_factors/results.json)|按路线、分组、控制、片段和共同位置保存全部汇总。|
|[reports/mq191_factors/summary.json](../reports/mq191_factors/summary.json)|GPU 和 CPU 的差值、耗时与内存。|
|[reports/mq191_factors/check.json](../reports/mq191_factors/check.json)|输入收据、复核条数及数值误差。|
|[reports/mq191_factors/effects.svg](../reports/mq191_factors/effects.svg)|固定位置改变方向时的双端命中数。|
|[reports/mq191_factors/next.md](../reports/mq191_factors/next.md)|下一轮沿肢体采样、平行对照与完整视频衔接。|
|[paper/human_spatial_v4/window_factors.md](../paper/human_spatial_v4/window_factors.md)|可复用的论文诊断段落及适用边界。|
|[docs/file_index_mq191.md](../docs/file_index_mq191.md)|本轮公开文件入口和私有产物说明。|

本机交接入口为 [docs/progress.md](progress.md) 的 TASK-MQ191。输入来自 [MQ188](file_index_mq188.md) 的响应表和两种半径的冻结测量、[MQ190](file_index_mq190.md) 的自动姿态、定位代理与预测。逐图输入、连续分差、目标与分组分别在运行目录 input、blind 和 scored。独立参考复算在 ref 与 ref-reused。保留原始日志、首版复核异常、退出码、负向检查、回归和校验表。视频、权重、逐例数据、运行缓存及机器信息留本机。全量参考入口已经短批演练，整包下载和解码仍属 MQ188，未产生全量结论。
