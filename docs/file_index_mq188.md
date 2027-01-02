# MQ188 · 跨人视频短批与恢复入口

用途　按[执行说明](../reports/mq188_stream/README.md)定位每个文件的输入和输出。脚本与方案在用，报告目录的 JSON 和 SVG 为生成文件。原视频、测量、作业入口与私有日志由本机交接记录定位。

|文件|用途|
|---|---|
|[scripts/mq188_fetch.py](../scripts/mq188_fetch.py)|从上轮视频清单和已验字节块续传官方合包，按块和全包核验，不覆盖既有块。|
|[scripts/mq188_data.py](../scripts/mq188_data.py)|从官方训练清单与三维封存件生成 13 人二维投影、帧位置和覆盖报告。|
|[scripts/mq188_media.py](../scripts/mq188_media.py)|读取已验压缩流，按训练白名单配对，逐帧检查时戳并保存本机抽帧、摘要和对齐图。|
|[scripts/mq188_bank.py](../scripts/mq188_bank.py)|用冻结参数计算九种左右腿方向组合，对照 CPU 与单卡预测。|
|[scripts/mq188_capture.py](../scripts/mq188_capture.py)|复用历史深度，对各新片段执行原图和反射推理，保存原始图、焦距和恢复收据。|
|[scripts/mq188_lock.py](../scripts/mq188_lock.py)|复算深度窗，按实际人员折选择预计算分差，封存且支持逐段复用。|
|[scripts/mq188_summary.py](../scripts/mq188_summary.py)|由评分脚本调用，输出按人等权、共同覆盖、重抽区间及双错分析。|
|[scripts/mq188_score.py](../scripts/mq188_score.py)|只用已封存的预测接入参考标签，输出逐时刻判断与汇总。|
|[scripts/mq188_audit.py](../scripts/mq188_audit.py)|使用标定与历史模型系数重算方向、各人计数、改对误伤和宏平均。|
|[scripts/mq188_plot.py](../scripts/mq188_plot.py)|离线读取汇总生成两人短批 SVG。|
|[tests/test_mq188.py](../tests/test_mq188.py)|用 unittest 核对区间、尾块、文件损坏、恢复与统计分母。|
|[reports/mq188_stream/protocol.md](../reports/mq188_stream/protocol.md)|固定样本、机位、比较、重抽单位及恢复条件。|
|[reports/mq188_stream/README.md](../reports/mq188_stream/README.md)|短批结果、解释限制、输入来源及复现命令。|
|[reports/mq188_stream/support.json](../reports/mq188_stream/support.json)|data 输出的完整几何输入范围和短批数量。|
|[reports/mq188_stream/results.json](../reports/mq188_stream/results.json)|score 输出的两人试算统计。|
|[reports/mq188_stream/summary.json](../reports/mq188_stream/summary.json)|bank 输出的 13 折数值对照与资源使用。|
|[reports/mq188_stream/check.json](../reports/mq188_stream/check.json)|audit 生成的短批独立复算计数。|
|[reports/mq188_stream/effects.svg](../reports/mq188_stream/effects.svg)|plot 生成的两人试算比较图。|
|[reports/mq188_stream/next.md](../reports/mq188_stream/next.md)|全量准备、运行与自动姿态诊断顺序。|
|[paper/human_spatial_v4/cross_person_video.md](../paper/human_spatial_v4/cross_person_video.md)|供论文引用的试算范围、方法与验证限制。|
|[docs/file_index_mq188.md](file_index_mq188.md)|本轮文件索引。|
