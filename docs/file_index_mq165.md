# MQ165 文件索引

从[报告](../reports/mq165_coupling/README.md)查阅原始输入、运行顺序与复现方式。按图响应、决策和运行日志仅保存在本机任务目录。

|路径|用途与状态|
|---|---|
|[scripts/mq165_stats.py](../scripts/mq165_stats.py)|活动库。输入五组响应、双序直答及匹配键，输出分差、分组、置换及成组重抽统计。|
|[scripts/mq165_inputs.py](../scripts/mq165_inputs.py)|活动库。供 lock 对齐原图、提示、姿态、配色和两套采集，返回封存的模型响应。|
|[scripts/mq165_lock.py](../scripts/mq165_lock.py)|活动入口。核对旧基线，写入按图分差、预查决策、分组覆盖与代码封存。|
|[scripts/mq165_score.py](../scripts/mq165_score.py)|活动入口。读取封存分差输出排序统计、差值和敏感性，不读问答答案。|
|[scripts/mq165_audit.py](../scripts/mq165_audit.py)|活动入口。读取原始词分与汇总，复算主比较、模拟与双候选决策，追加共同图对。|
|[tests/test_mq165.py](../tests/test_mq165.py)|活动测试。用 unittest 发现该文件，合成输入检验侧别定向、换名、分母、置换和回退。|
|[reports/mq165_coupling/README.md](../reports/mq165_coupling/README.md)|活动报告。含主要结果、复算说明、限制与命令。|
|[reports/mq165_coupling/protocol.md](../reports/mq165_coupling/protocol.md)|事前方案。规定比较、解释、成本范围和补充的无答案预查。|
|[reports/mq165_coupling/coverage.json](../reports/mq165_coupling/coverage.json)|生成汇总。lock 输出的可用范围、改答和词分差统计。|
|[reports/mq165_coupling/summary.json](../reports/mq165_coupling/summary.json)|生成汇总。score 输出的效应、波动和条件对照。|
|[reports/mq165_coupling/audit.json](../reports/mq165_coupling/audit.json)|生成汇总。audit 输出的复核范围和共同图片对照。|
|[reports/mq165_coupling/coupling.svg](../reports/mq165_coupling/coupling.svg)|图表。按 summary.json 中 matched 的 score 与 interval 绘制，横轴为等权排序一致性。|
|[reports/mq165_coupling/next.md](../reports/mq165_coupling/next.md)|后续方案与覆盖预查。含无答案复算命令，尚未训练。|
|[docs/file_index_mq165.md](../docs/file_index_mq165.md)|活动索引。本页逐项定位源码、测试、报告和汇总。|
