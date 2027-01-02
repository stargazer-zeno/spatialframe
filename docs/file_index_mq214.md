# MQ214 文件索引

用途　定位[原生同人多问资格核验](../reports/mq214_groups/README.md)的有效脚本、测试及生成产物。入口和参数见报告。所有原图、逐题内容、计算节点配置及原始日志保留在本地。

| 文件 | 用途与输入输出 |
|---|---|
| [scripts/mq214_coverage.py](../scripts/mq214_coverage.py) | 读取无答案清单、版本收据及历史分组，生成同人题对上界与统计。 |
| [scripts/mq214_audit.py](../scripts/mq214_audit.py) | 重读官方输入和图像，复算 RGB 指纹，穷举配对后核对汇总。 |
| [tests/test_mq214.py](../tests/test_mq214.py) | 合成样本测试同来源、同题、同图及跨题型等情况。 |
| [tests/test_mq214_audit.py](../tests/test_mq214_audit.py) | 测试编码和尺寸、无效标识、空分母及复核分歧。 |
| [reports/mq214_groups/protocol.md](../reports/mq214_groups/protocol.md) | 记录既定资格条件、停止规则及查验顺序。 |
| [reports/mq214_groups/README.md](../reports/mq214_groups/README.md) | 说明样本覆盖、估计边界、结论及复现命令。 |
| [reports/mq214_groups/coverage.json](../reports/mq214_groups/coverage.json) | 主程序生成的分母、候选组、排除和不可估计项。 |
| [reports/mq214_groups/audit.json](../reports/mq214_groups/audit.json) | 独立程序生成的解码量、题对数及核对结果。 |
| [reports/mq214_groups/prompts.json](../reports/mq214_groups/prompts.json) | 报告中的补充命令统计原文和选项顺序完全相同的跨图覆盖。 |
| [reports/mq214_groups/potential.json](../reports/mq214_groups/potential.json) | 报告中的补充命令核对历史文本规则可影响的分组数量。 |
| [reports/mq214_groups/next.md](../reports/mq214_groups/next.md) | 列出待执行的同题异图对照与独立视频作业核验。 |
| [docs/file_index_mq214.md](../docs/file_index_mq214.md) | 本轮脚本及产物导航。 |
| [paper/human_spatial_v4/question_groups.md](../paper/human_spatial_v4/question_groups.md) | 供论文使用的评估单位及局限表述。 |
