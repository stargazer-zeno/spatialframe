# MQ169 · 文件索引

按文件定位本次工具、输入输出和实际状态。从[主报告](../reports/mq169_external/README.md)查阅运行条件与命令。前序见 [MQ168](file_index_mq168.md)。

|文件|用途与状态|
|---|---|
|[scripts/mq169_source.py](../scripts/mq169_source.py)|在用入口。从公开 LSP 压缩包中按白名单读取关节名、划分、图像标识与配对，输出去图名索引。|
|[scripts/mq169_coverage.py](../scripts/mq169_coverage.py)|在用入口。由索引和摘要检查划分、关节覆盖、重复与设计功效，仅输出汇总。|
|[scripts/mq169_joint.py](../scripts/mq169_joint.py)|在用库。为给定位置和自动关节执行冻结的深度排序，按传入点序返回近侧或无票。|
|[scripts/mq169_compat.py](../scripts/mq169_compat.py)|在用入口。核对历史训练侧归档中的中点和关节，复算两次深度差、交换关系及一致数。|
|[tests/test_mq169.py](../tests/test_mq169.py)|在用测试。合成数据覆盖白名单、重复对、索引异常、功效、位序与拒答，按报告命令运行。|
|[reports/mq169_external/README.md](../reports/mq169_external/README.md)|在用报告。区分外部发行与训练侧观察，列出结果、限制及命令。|
|[reports/mq169_external/protocol.md](../reports/mq169_external/protocol.md)|冻结方案。外部发行、字段与覆盖口径。|
|[reports/mq169_external/compatibility.md](../reports/mq169_external/compatibility.md)|冻结补充。历史深度归档的关节对照和检查标准。|
|[reports/mq169_external/sources.md](../reports/mq169_external/sources.md)|在用资料。根据文献和作者代码确定数据身份、关节定义和方向。|
|[reports/mq169_external/compat.json](../reports/mq169_external/compat.json)|生成汇总。compat 读取旧归档生成，逐部位列出支持、变化及重合。|
|[reports/mq169_external/bounds.json](../reports/mq169_external/bounds.json)|生成汇总。按报告枚举旧合计允许的正确性分配。范围不表示实测成绩。|
|[reports/mq169_external/effects.svg](../reports/mq169_external/effects.svg)|生成图。compat.json 的 accepted 分组内按 same、reverse、lost 画比例并注明计数。|
|[reports/mq169_external/next.md](../reports/mq169_external/next.md)|在用计划。由取点对照约束下一轮错误预警检验。|
|[paper/human_spatial_v4/sampling.md](../paper/human_spatial_v4/sampling.md)|论文草稿。从训练侧稳定性统计阐明外部关节验证的适用范围。|
|[docs/file_index_mq169.md](../docs/file_index_mq169.md)|在用索引。查本次命令、输入输出和文件状态。|
