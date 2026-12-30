# MQ161 · 人体参考系与工具证据

2026-12-30。本页用于定位当前阶段的脚本、测试、汇总和复现依赖。先读[研究报告](../reports/mq161_evidence/README.md)与[主协议](../reports/mq161_evidence/protocol.md)。

|文件|用途及状态|
|---|---|
|[scripts/mq161_evidence.py](../scripts/mq161_evidence.py)|供 lock 调用，复原训练图与折号、实际姿态路径、局部对应和冻结深度差|
|[scripts/mq161_policy.py](../scripts/mq161_policy.py)|供 lock 调用，选择复查题、分层等额排序及输入账单|
|[scripts/mq161_lock.py](../scripts/mq161_lock.py)|核对旧训练档案并封存两模型的动作与 HICO 盲预测|
|[scripts/mq161_score.py](../scripts/mq161_score.py)|封存后统计原题成败、成本对照、动作与映射分解|
|[scripts/mq161_sensitivity.py](../scripts/mq161_sensitivity.py)|事后核对 58 题的读出对照及与以前复查的组合|
|[tests/test_mq161.py](../tests/test_mq161.py)|无数据单测，覆盖极性、匹配、缺答、分层与互斥范围|
|[reports/mq161_evidence/README.md](../reports/mq161_evidence/README.md)|研究判断、复现实验命令、成本及限制|
|[reports/mq161_evidence/protocol.md](../reports/mq161_evidence/protocol.md)|本轮训练答案接入前的研究方案|
|[reports/mq161_evidence/coverage.json](../reports/mq161_evidence/coverage.json)|可用观测、标记稳定性和调用计数|
|[reports/mq161_evidence/summary.json](../reports/mq161_evidence/summary.json)|主结果、分层与配对统计、HICO 错误分解|
|[reports/mq161_evidence/sensitivity.md](../reports/mq161_evidence/sensitivity.md)|主结果后的对照设计|
|[reports/mq161_evidence/sensitivity.json](../reports/mq161_evidence/sensitivity.json)|24 个读出、保留原判与互斥组合的核算|
|[reports/mq161_evidence/next.md](../reports/mq161_evidence/next.md)|下一阶段同主题验证方案|
|[docs/file_index_mq161.md](../docs/file_index_mq161.md)|本轮索引及运行材料说明|

本轮仅回放历史训练记录。脚本与报告可直接读取。重算需原 MQ8、16、31、32、33、39、57、60、61、69、77、79、80、83、138、151、158 的封存，追加组合还需 MQ160 原复查记录。保留各自的生成脚本、版本及封存摘要。无需加载模型、深度图和原始照片。Git 不含私有训练档案、答案文件、逐题决策、机器位置或凭据。
