# MQ189 · 自动人体定位文件索引

用途　查阅 [MQ189 报告](../reports/mq189_pose/README.md)时定位代码和汇总文件。脚本参数、输入收据、运行顺序与输出见报告，所有原始记录只存本地。按文件级入口保留历史版本。

|路径|状态|用途和接口|
|---|---|---|
|[scripts/mq189_capture.py](../scripts/mq189_capture.py)|在用|运行离线人物检测与 RTMW，读取训练 RGB 缓存和权重，封存全图与人框|
|[scripts/mq189_measure.py](../scripts/mq189_measure.py)|在用|锁定自动姿态后复用先前深度，核对原始读数并写入三组特征|
|[scripts/mq189_lock.py](../scripts/mq189_lock.py)|在用|固定留人折重算七组输入的方向与未决，封存无目标分差|
|[scripts/mq189_stats.py](../scripts/mq189_stats.py)|在用|由计分入口调用，汇总定位冲突、交换迹象、双机位结果及交互|
|[scripts/mq189_score.py](../scripts/mq189_score.py)|在用|接入上轮已核验的三维目标与旧决策，生成统计和私有匹配记录|
|[scripts/mq189_audit.py](../scripts/mq189_audit.py)|在用|按框和标定投影复核覆盖及命中变动，复算单图和配对计数|
|[scripts/mq189_plot.py](../scripts/mq189_plot.py)|在用|从结果与复核摘要生成公开统计图|
|[scripts/mq189_sheet.py](../scripts/mq189_sheet.py)|在用|按已封存图像和坐标绘制本地排查图，不公开图片|
|[tests/test_mq189.py](../tests/test_mq189.py)|在用|按 unittest 运行合成边界、无效值、路由及交互检查|
|[reports/mq189_pose/protocol.md](../reports/mq189_pose/protocol.md)|在用|事前固定定位与采样比较，按报告运行|
|[reports/mq189_pose/README.md](../reports/mq189_pose/README.md)|在用|结果、限制、核验和复现入口|
|[reports/mq189_pose/support.json](../reports/mq189_pose/support.json)|在用|按传感器汇总有效关节和取样规模|
|[reports/mq189_pose/results.json](../reports/mq189_pose/results.json)|生成|计分入口输出，两路线、两窗口、四格对照和定位统计|
|[reports/mq189_pose/summary.json](../reports/mq189_pose/summary.json)|生成|冻结分差的 CPU 与 GPU 一致性、方法顺序及耗时|
|[reports/mq189_pose/check.json](../reports/mq189_pose/check.json)|生成|审计入口输出，按髋中点覆盖复核变化来源|
|[reports/mq189_pose/effects.svg](../reports/mq189_pose/effects.svg)|生成|主窗配对结果及两机位的选人覆盖图|
|[reports/mq189_pose/next.md](../reports/mq189_pose/next.md)|生成|阅读后在原试算集检验选人与误差关系，继续准备主比较|
|[paper/human_spatial_v4/automatic_pose.md](../paper/human_spatial_v4/automatic_pose.md)|计划|论文误差分析草稿，结合报告核查适用范围|
|[docs/file_index_mq189.md](../docs/file_index_mq189.md)|草稿|本轮文件、用途与使用状态|
