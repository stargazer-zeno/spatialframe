# MQ196 · 问句选择和几何测量文件索引

用途　衔接[项目总索引](file_index.md)。可执行脚本的命令和输入依赖见[复算说明](../reports/mq196_route/README.md)。运行中的归档校验和逐题记录以本机交接为准。以下代码与测试用于冻结实验复核，计划尚未运行。

|路径|用途及状态|
|---|---|
|[`scripts/mq196_views.py`](../scripts/mq196_views.py)|供题面、捕获与计票使用，定义净化、菜单、顺序还原和分层打乱。|
|[`scripts/mq196_panel.py`](../scripts/mq196_panel.py)|核对题面、索引、姿态与来源，导出去重问题集和行映射。|
|[`scripts/mq196_capture.py`](../scripts/mq196_capture.py)|从冻结的模型和净化问句取得双序分数及用量，写入本地。|
|[`scripts/mq196_lock.py`](../scripts/mq196_lock.py)|复用两轴和原始预测，生成策略、回退位置及置换后封存。|
|[`scripts/mq196_score.py`](../scripts/mq196_score.py)|封存后回放历史命中，生成分层与分组统计。|
|[`scripts/mq196_audit.py`](../scripts/mq196_audit.py)|由另一命中锚点及原始分数重算答案及分组比较。|
|[`scripts/mq196_skeleton.py`](../scripts/mq196_skeleton.py)|读取 MQ180 留人预测，按真实符号统计双轴错误。|
|[`scripts/mq196_plot.py`](../scripts/mq196_plot.py)|由三份汇总生成对照图。|
|[`tests/test_mq196_views.py`](../tests/test_mq196_views.py)|合成问题净化与平局、菜单映射测试。|
|[`tests/test_mq196_scope.py`](../tests/test_mq196_scope.py)|分层置换可重复性和退化情形。|
|[`tests/test_mq196.py`](../tests/test_mq196.py)|验证候选、回退、打乱、分组及方向统计。|
|[`reports/mq196_route/protocol.md`](../reports/mq196_route/protocol.md)|冻结输入、指标、回退和计算预算。|
|[`reports/mq196_route/README.md`](../reports/mq196_route/README.md)|结论、证据限制、成本和复算命令。|
|[`reports/mq196_route/work.json`](../reports/mq196_route/work.json)|生成，去重后的成本和合成题对照。|
|[`reports/mq196_route/results.json`](../reports/mq196_route/results.json)|生成，命中、配对比较及置换。|
|[`reports/mq196_route/recount.json`](../reports/mq196_route/recount.json)|生成，计分前选择、冲突和改答范围。|
|[`reports/mq196_route/skeleton.json`](../reports/mq196_route/skeleton.json)|生成，已知真值时双轴误差分解。|
|[`reports/mq196_route/audit.json`](../reports/mq196_route/audit.json)|生成，计分复核规模和收据。|
|[`reports/mq196_route/effects.svg`](../reports/mq196_route/effects.svg)|生成，问答与骨架结果图。|
|[`reports/mq196_route/next.md`](../reports/mq196_route/next.md)|计划，下一步的三维位移对照。|
|[`paper/human_spatial_v4/question_frame.md`](../paper/human_spatial_v4/question_frame.md)|论文材料，训练侧负结果与测量局限。|
|[`docs/file_index_mq196.md`](file_index_mq196.md)|当前索引，逐项说明使用位置。|
