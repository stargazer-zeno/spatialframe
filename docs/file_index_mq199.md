# MQ199 · 人物与关节定位干预索引

用途　衔接[项目索引](file_index.md)。查看[报告](../reports/mq199_groups/README.md)和复算入口。替换坐标、逐图预测和详细日志留在本机。

| 路径 | 用途和状态 |
|---|---|
|[`scripts/mq199_data.py`](../scripts/mq199_data.py)|复核 MQ198 封存输入，构造整人替换和关节子集。|
|[`scripts/mq199_apply.py`](../scripts/mq199_apply.py)|对去重的单机位输入做双精度回归，核对历史输出与 CPU。|
|[`scripts/mq199_stats.py`](../scripts/mq199_stats.py)|按双机位全对分解配对得失和组间交互。|
|[`scripts/mq199_score.py`](../scripts/mq199_score.py)|在预测锁定后接入目标，保存每对结果与汇总。|
|[`scripts/mq199_audit.py`](../scripts/mq199_audit.py)|另算选框、逐项多项式、得失、区间和子集加权贡献。|
|[`scripts/mq199_plot.py`](../scripts/mq199_plot.py)|使用两份结果汇总生成图表。|
|[`tests/test_mq199_data.py`](../tests/test_mq199_data.py)|合成候选冲突、拒选、关节替换边界测试。|
|[`tests/test_mq199.py`](../tests/test_mq199.py)|互补、抵消、单端、共同作答和个体等权测试。|
|[`reports/mq199_groups/protocol.md`](../reports/mq199_groups/protocol.md)|实验前冻结的干预和分组。|
|[`reports/mq199_groups/README.md`](../reports/mq199_groups/README.md)|发现、解释、限制和复算命令。|
|[`reports/mq199_groups/support.json`](../reports/mq199_groups/support.json)|生成，覆盖与输入规模。|
|[`reports/mq199_groups/work.json`](../reports/mq199_groups/work.json)|生成，单卡开销与重放差异。|
|[`reports/mq199_groups/results.json`](../reports/mq199_groups/results.json)|生成，按人和分层的换人统计。|
|[`reports/mq199_groups/joints.json`](../reports/mq199_groups/joints.json)|生成，三种机位干预、八种关节组合和逐人分解。|
|[`reports/mq199_groups/audit.json`](../reports/mq199_groups/audit.json)|生成，独立数值核对，分别计视图与时刻。|
|[`reports/mq199_groups/effects.svg`](../reports/mq199_groups/effects.svg)|生成，选人及关节变化。|
|[`reports/mq199_groups/next.md`](../reports/mq199_groups/next.md)|计划，自动动作主体选择与视频主项顺序。|
|[`paper/human_spatial_v4/pose_interventions.md`](../paper/human_spatial_v4/pose_interventions.md)|论文素材，分离定位影响与测量瓶颈。|
|[`docs/file_index_mq199.md`](file_index_mq199.md)|当前索引。|
