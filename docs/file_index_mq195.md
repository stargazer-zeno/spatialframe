# MQ195 · 文件索引

用途　从[实验报告](../reports/mq195_photos/README.md)的命令复查本轮迁移。脚本和测试均为有效版本。JSON 和 SVG 是不可据以恢复逐题数据的公开汇总。

|文件|用途|
|---|---|
|[scripts/mq195_views.py](../scripts/mq195_views.py)|实现单图预测、折间平均、题意极性和改票上界，供 apply 与 check 调用。|
|[scripts/mq195_apply.py](../scripts/mq195_apply.py)|将冻结六组参数应用到 85 行姿态，保存单图与批量分差。|
|[scripts/mq195_check.py](../scripts/mq195_check.py)|在 CPU 重算预测，与旧流程对齐后封存答案。|
|[scripts/mq195_score.py](../scripts/mq195_score.py)|用冻结回答与历史命中进行回放，分别统计分组与人物框。|
|[scripts/mq195_audit.py](../scripts/mq195_audit.py)|用不同锚点、单图预测和分组重抽独立复核回答及统计。|
|[scripts/mq195_diagnose.py](../scripts/mq195_diagnose.py)|事后分解分差缩放及轴分歧所在的历史组，不调整预测。|
|[scripts/mq195_plot.py](../scripts/mq195_plot.py)|读取聚合表，输出改票和分歧比较图。|
|[tests/test_mq195_views.py](../tests/test_mq195_views.py)|检查方向、数值边界、截距、单图和批次计算。|
|[tests/test_mq195_scope.py](../tests/test_mq195_scope.py)|检查改票上界、回退及原行号映射。|
|[tests/test_mq195.py](../tests/test_mq195.py)|检查二元命中重放、分层、统计与未答。|
|[reports/mq195_photos/protocol.md](../reports/mq195_photos/protocol.md)|事先固定的输入、比较、评测口径和停止条件。|
|[reports/mq195_photos/README.md](../reports/mq195_photos/README.md)|结论、边界、对照、实测环境与命令。|
|[reports/mq195_photos/work.json](../reports/mq195_photos/work.json)|本轮姿态回归的耗时及分配。|
|[reports/mq195_photos/results.json](../reports/mq195_photos/results.json)|逐组答对数、改对和误伤及不确定性。|
|[reports/mq195_photos/recount.json](../reports/mq195_photos/recount.json)|计分前的数值复算、分歧及上界。|
|[reports/mq195_photos/diagnostic.json](../reports/mq195_photos/diagnostic.json)|事后投影分解和分歧组分布。|
|[reports/mq195_photos/audit.json](../reports/mq195_photos/audit.json)|另一套计算复核的覆盖范围。|
|[reports/mq195_photos/effects.svg](../reports/mq195_photos/effects.svg)|报告图，来自 recount、results 和 diagnostic。|
|[reports/mq195_photos/next.md](../reports/mq195_photos/next.md)|下一阶段固定回答、只改变参考系选择的机制比较。|
|[paper/human_spatial_v4/depth_to_answer.md](../paper/human_spatial_v4/depth_to_answer.md)|供方法论文使用的冻结迁移段落。|
|[docs/file_index_mq195.md](../docs/file_index_mq195.md)|本轮文件和本地证据入口。|

本机使用[进度](progress.md)中的任务标识 TASK-MQ195。原姿态和 19 组历史回答在 MQ181，训练参数在 MQ194。新目录 apply 保存实际配置、GPU 分差与收据，blind 保存封存预测与计分前复核，scored 与 replay 含命中掩码、聚合表及两次计分收据，根目录有复算、诊断、阶段命令、日志、测试和校验表。各运行目录独立保留。
