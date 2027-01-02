# MQ178 · 持物手核验文件索引

2027-01-02。从[本轮报告](../reports/mq178_hands/README.md)进入。逐图输入、模型读数、参考侧别和执行日志留在本机。以下只含代码、合成测试、汇总和研究文档。

| 文件 | 用途 |
|---|---|
| [scripts/mq178_views.py](../scripts/mq178_views.py) | 重建人物框、腕环、问题和输入摘要 |
| [scripts/mq178_roster.py](../scripts/mq178_roster.py) | 冻结双腕清单、回退、历史对照和成本 |
| [scripts/mq178_capture.py](../scripts/mq178_capture.py) | 单卡采集末位分数并核对前八张 |
| [scripts/mq178_readout.py](../scripts/mq178_readout.py) | 在接触参考前封存预估侧别和输入成本 |
| [scripts/mq178_stats.py](../scripts/mq178_stats.py) | 按物名计算区间、检验和冲突分组 |
| [scripts/mq178_score.py](../scripts/mq178_score.py) | 关联已封存预测、动作侧别及固定物框 |
| [scripts/mq178_audit.py](../scripts/mq178_audit.py) | 分别在评分前后复算决策与指标 |
| [scripts/mq178_plot.py](../scripts/mq178_plot.py) | 用汇总生成矢量图 |
| [tests/test_mq178.py](../tests/test_mq178.py) | 输入与冻结流程合成测试 |
| [tests/test_mq178_stats.py](../tests/test_mq178_stats.py) | 统计与错误保护合成测试 |
| [reports/mq178_hands/protocol.md](../reports/mq178_hands/protocol.md) | 推理前确定的设计 |
| [reports/mq178_hands/conflict.md](../reports/mq178_hands/conflict.md) | 评分前补记的描述性分组 |
| [reports/mq178_hands/README.md](../reports/mq178_hands/README.md) | 本轮结果、解释及复现命令 |
| [reports/mq178_hands/coverage.json](../reports/mq178_hands/coverage.json) | 生成的范围、计算开销与漂移 |
| [reports/mq178_hands/results.json](../reports/mq178_hands/results.json) | 生成的命中、配对及分组统计 |
| [reports/mq178_hands/check.json](../reports/mq178_hands/check.json) | 复算覆盖计数 |
| [reports/mq178_hands/effects.svg](../reports/mq178_hands/effects.svg) | 生成的模型比较图 |
| [reports/mq178_hands/next.md](../reports/mq178_hands/next.md) | 下一阶段物名与遮挡实验计划 |
| [paper/human_spatial_v4/hands.md](../paper/human_spatial_v4/hands.md) | 英文论文分析草稿 |
| [docs/file_index_mq178.md](../docs/file_index_mq178.md) | 本页 |
