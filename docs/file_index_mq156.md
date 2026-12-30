# MQ156 文件索引

列出当前可用的计数方法、封存的预定比较、补充复核及汇总。使用前阅读[实验报告](../reports/mq156_support/README.md)中的输入条件和复现顺序。

|文件|用途和输入输出|
|---|---|
|[scripts/mq156_geometry.py](../scripts/mq156_geometry.py)|从 MQ154 固定的参考框集合生成无配对信息的几何决定，校验两种置换。|
|[scripts/mq156_pairs.py](../scripts/mq156_pairs.py)|供审计程序关联单侧记录、枚举人对、核查不同坐标与按照片汇总。|
|[scripts/mq156_audit.py](../scripts/mq156_audit.py)|核对封存与旧比较，复核全体首对、补充人对和自动检测的各层结果。|
|[scripts/mq156_recount.py](../scripts/mq156_recount.py)|从 MQ38 原记录直接复算同侧、横序与最近中心，汇总保留与排除记录。|
|[scripts/mq156_filters.py](../scripts/mq156_filters.py)|按原版 HAKE、Halpe 和已核验的复算结果，拆出同侧记录的排除原因。|
|[tests/test_mq156_support.py](../tests/test_mq156_support.py)|离线合成框测试几何、身份关联、缺失、重复、照片数及坐标敏感性。|
|[reports/mq156_support/protocol.md](../reports/mq156_support/protocol.md)|冻结主分母、可判条件、几何规则和停止判断。|
|[reports/mq156_support/sensitivity.md](../reports/mq156_support/sensitivity.md)|主表之后、独立几何复算之前记录的筛选偏差检查。|
|[reports/mq156_support/summary.json](../reports/mq156_support/summary.json)|主程序生成的首对、全体人对、坐标变体和自动候选汇总。|
|[reports/mq156_support/recount.json](../reports/mq156_support/recount.json)|由原始持有者记录复算的筛选前后计数。|
|[reports/mq156_support/filters.json](../reports/mq156_support/filters.json)|各排除原因与顺序不符的交叉统计。|
|[reports/mq156_support/README.md](../reports/mq156_support/README.md)|实验设计、结果、公开来源局限、停止决定和复现命令。|
|[docs/file_index_mq156.md](../docs/file_index_mq156.md)|本次公开交接索引。原始输入与逐条明细在本地档案。|
