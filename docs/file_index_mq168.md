# MQ168 · 文件索引

本页按路径提供本阶段文件的用途、状态与输入输出。从[报告](../reports/mq168_transfer/README.md)查阅完整命令和复现条件，前序见 [MQ167](file_index_mq167.md)。

|文件|用途与状态|
|---|---|
|[scripts/mq168_policy.py](../scripts/mq168_policy.py)|在用库。输入测量、问题方向与固定列表，给出六项票及选项映射，供 fit 和 replay 调用。|
|[scripts/mq168_fit.py](../scripts/mq168_fit.py)|在用入口。读取冻结训练键及白名单答案，输出列表与封存。|
|[scripts/mq168_overlap.py](../scripts/mq168_overlap.py)|在用库。由 replay 调用，核对原题与既有数据身份，返回重合标记。|
|[scripts/mq168_replay.py](../scripts/mq168_replay.py)|在用入口。读取列表、原生输入和历史工具收据，封存各方法预测和覆盖。|
|[scripts/mq168_score.py](../scripts/mq168_score.py)|受限入口。在隔离环境中一次性对冻结预测计分，仅本地保存逐题结果。|
|[scripts/mq168_audit.py](../scripts/mq168_audit.py)|在用入口。由历史失分和封存命中复算差值、区间及费用，生成汇总。|
|[tests/test_mq168.py](../tests/test_mq168.py)|在用测试。合成输入，按报告命令核对策略、完整性与配对统计。|
|[reports/mq168_transfer/README.md](../reports/mq168_transfer/README.md)|在用报告。说明适用范围、统计与命令。|
|[reports/mq168_transfer/protocol.md](../reports/mq168_transfer/protocol.md)|冻结方案。约定历史输入、评分、统计和结论边界。|
|[reports/mq168_transfer/coverage.json](../reports/mq168_transfer/coverage.json)|生成汇总。replay 的无答案差异、重合与成本。|
|[reports/mq168_transfer/lists.json](../reports/mq168_transfer/lists.json)|生成列表。fit 输出的五组固定顺序及符号。|
|[reports/mq168_transfer/results.json](../reports/mq168_transfer/results.json)|生成统计。audit 输出的分项、共享错误、配对推断及原序和循环结果。|
|[reports/mq168_transfer/effects.svg](../reports/mq168_transfer/effects.svg)|生成图。左侧为 results 的 measured 命中数，右侧为 total 配对增量和主来源组区间。|
|[reports/mq168_transfer/next.md](../reports/mq168_transfer/next.md)|在用安排。根据结果核对公开原题与关节深度来源。|
|[paper/human_spatial_v4/transfer.md](../paper/human_spatial_v4/transfer.md)|在用论文草稿。引用冻结结果，界定方向与选测量的贡献。|
|[docs/file_index_mq168.md](../docs/file_index_mq168.md)|在用索引。按路径定位本次文件和用途。|
