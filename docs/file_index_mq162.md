# MQ162 文件索引

用途为从[报告](../reports/mq162_views/README.md)定位脚本、输入和汇总。运行顺序及变量见报告复现段。逐题状态、系数、供体名单、检查日志与本机交接保存在原运行目录，不随 Git 发布。

|路径|状态、输入输出与用法|
|---|---|
|[scripts/mq162_roster.py](../scripts/mq162_roster.py)|活动脚本。用 MQ16 与 MQ161 的盲记录构建同折同题供体、回退名单和覆盖汇总。|
|[scripts/mq162_kernel.py](../scripts/mq162_kernel.py)|活动库。供拟合入口将五套内积转为九种核，计算自由截距解和有效自由度。|
|[scripts/mq162_fit.py](../scripts/mq162_fit.py)|活动脚本。读训练折、历史状态、MQ158 拟合与新名单，核对参考并封存折外分差及行动。|
|[scripts/mq162_verify.py](../scripts/mq162_verify.py)|活动脚本。独立中心化训练特征并求增广系统，逐项核验系数、分差和行动，生成复核记录。|
|[scripts/mq162_score.py](../scripts/mq162_score.py)|活动脚本。核对名单、拟合和复核标识后连接训练标注，输出分层对照、置换与区间。|
|[tests/test_mq162.py](../tests/test_mq162.py)|活动测试。按 unittest 发现该文件，合成输入检验折隔离、核、供体、缺答和按题加权。|
|[reports/mq162_views/README.md](../reports/mq162_views/README.md)|活动报告。阅读回退和独立读出对照，按示例复现并检查异答覆盖。|
|[reports/mq162_views/protocol.md](../reports/mq162_views/protocol.md)|冻结方案。查阅新增拟合前锁定的口径、对照与取舍原则。|
|[reports/mq162_views/coverage.json](../reports/mq162_views/coverage.json)|生成汇总。roster 输出的匹配规模、供体来源、可选数量、部位和折别。|
|[reports/mq162_views/fit.json](../reports/mq162_views/fit.json)|生成汇总。fit 输出的参考误差、自由度、耗时和输入标识。|
|[reports/mq162_views/verify.json](../reports/mq162_views/verify.json)|生成汇总。verify 输出的最大误差、比对规模和版本。|
|[reports/mq162_views/summary.json](../reports/mq162_views/summary.json)|生成汇总。score 输出的九种读出、原判、互补性、全部换图对照和分组重抽。|
|[reports/mq162_views/next.md](../reports/mq162_views/next.md)|计划文档。按原有 HICO 训练档案设计动作选择检查，尚未执行。|
|[docs/file_index_mq162.md](../docs/file_index_mq162.md)|活动索引。本页指向实现、命令、冻结方案和生成记录。|
