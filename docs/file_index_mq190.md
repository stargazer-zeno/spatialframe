# MQ190 · 双机位人物选择与空间次序

用途　记录本轮各文件的入口、输入输出和状态。执行顺序与参数见[实验报告](../reports/mq190_subject/README.md)。所有图像、运行日志和逐项结果留在本机。

|文件|状态|用途|
|---|---|---|
|[scripts/mq190_rgb.py](../scripts/mq190_rgb.py)|在用|复原 120 张旧帧并核对历史 SHA-256，输出私有 RGB 与顺序收据|
|[scripts/mq190_capture.py](../scripts/mq190_capture.py)|在用|新增图像推理并继承 16 张历史观测，输出四种规则的统一选择|
|[scripts/mq190_measure.py](../scripts/mq190_measure.py)|在用|读取原始深度图，按自动位置计算两种窗口的局部方向|
|[scripts/mq190_lock.py](../scripts/mq190_lock.py)|在用|按受试者的留出折计算各头连续分差，核对 CPU 后封存|
|[scripts/mq190_stats.py](../scripts/mq190_stats.py)|在用|计分模块调用，汇总位置检查、双端分层、窗口交集与关节侧别|
|[scripts/mq190_score.py](../scripts/mq190_score.py)|在用|读入已封存预测，挂接标定投影与目标，输出完整分母和结果|
|[scripts/mq190_audit.py](../scripts/mq190_audit.py)|在用|用独立标量实现复核选择、分层计分与方向计数|
|[scripts/mq190_windows.py](../scripts/mq190_windows.py)|在用|读取已封存两窗结果，统计方向改变与缺测模式|
|[scripts/mq190_plot.py](../scripts/mq190_plot.py)|在用|将结果及两窗分析画成公开汇总图|
|[tests/test_mq190.py](../tests/test_mq190.py)|在用|通过 unittest 验证排序、身份分层、缺失、留人折与分母|
|[tests/test_mq190_windows.py](../tests/test_mq190_windows.py)|在用|通过 unittest 验证方向新增、消失、翻号与空组|
|[reports/mq190_subject/protocol.md](../reports/mq190_subject/protocol.md)|在用|在新增检测前冻结流程、分组和口径|
|[reports/mq190_subject/README.md](../reports/mq190_subject/README.md)|在用|本轮发现、限制、运行命令和摘要|
|[reports/mq190_subject/support.json](../reports/mq190_subject/support.json)|生成|输入和有效点计数，见 measure|
|[reports/mq190_subject/results.json](../reports/mq190_subject/results.json)|生成|完整分母、计分、逐人逐段与身份分层，见 score|
|[reports/mq190_subject/summary.json](../reports/mq190_subject/summary.json)|生成|冻结模型 CPU 与 GPU 分差复核，见 lock|
|[reports/mq190_subject/check.json](../reports/mq190_subject/check.json)|生成|计数复核结果，见 audit|
|[reports/mq190_subject/windows.json](../reports/mq190_subject/windows.json)|生成|两个原定半径的事后变化分解，见 windows|
|[reports/mq190_subject/effects.svg](../reports/mq190_subject/effects.svg)|生成|绘图入口输出的汇总对照|
|[reports/mq190_subject/next.md](../reports/mq190_subject/next.md)|计划|上一轮证据引出的受控诊断及完整任务准备|
|[paper/human_spatial_v4/subject_conflict.md](../paper/human_spatial_v4/subject_conflict.md)|草稿|记录可供论文讨论的证据和适用范围|
|[docs/file_index_mq190.md](../docs/file_index_mq190.md)|在用|导航表及状态定义|
