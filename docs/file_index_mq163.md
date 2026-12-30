# MQ163 文件索引

从[实验报告](../reports/mq163_conflict/README.md)查阅运行次序和输入版本，再按下表定位实现。原始缓存、训练数据、逐图决策和运行日志保留在当前开发机的本轮运行目录，Git 只记录实现与汇总。

|路径|用途与状态|
|---|---|
|[scripts/mq163_policy.py](../scripts/mq163_policy.py)|活动库。供封存入口将对齐分差、姿态与工具判断转成 15 种决策、恢复条件和成本。|
|[scripts/mq163_lock.py](../scripts/mq163_lock.py)|活动脚本。锁定 MQ150、MQ161 与原有训练回答，生成重放预测、偏移和覆盖清单。|
|[scripts/mq163_wrists.py](../scripts/mq163_wrists.py)|活动库。仅由评分入口在封存后调用，复核 MQ61、MQ77、MQ87 参考腕并分解可观察的动作选择与映射。|
|[scripts/mq163_score.py](../scripts/mq163_score.py)|活动脚本。连接冻结决策和原有训练侧别、物框、腕点，输出分组比较、置信区间和随机恢复分布。|
|[scripts/mq163_audit.py](../scripts/mq163_audit.py)|活动脚本。复算已封存的预测、IoU、改对与误伤，输出评分后的方向和恢复上限。|
|[tests/test_mq163.py](../tests/test_mq163.py)|活动测试。用 unittest 发现该文件，合成输入覆盖冲突、符号、偏移、边界、错误抵消和精确概率。|
|[reports/mq163_conflict/README.md](../reports/mq163_conflict/README.md)|活动报告。读主结果、限制与复现命令。|
|[reports/mq163_conflict/protocol.md](../reports/mq163_conflict/protocol.md)|冻结方案。含原双序一致主比较与覆盖核对后增补的字母偏移校准。|
|[reports/mq163_conflict/coverage.json](../reports/mq163_conflict/coverage.json)|生成汇总。lock 输出的输入费用、可用判断与无标签覆盖。|
|[reports/mq163_conflict/summary.json](../reports/mq163_conflict/summary.json)|生成汇总。score 输出的原分母、近重复剔除、联合与腕点诊断。|
|[reports/mq163_conflict/audit.json](../reports/mq163_conflict/audit.json)|生成汇总。audit 输出的独立复算记录、置信度对照重合与可变更范围。|
|[reports/mq163_conflict/next.md](../reports/mq163_conflict/next.md)|计划与预查。含 MQ86 换位与重复图覆盖重放命令，下一阶段效果尚未测定。|
|[docs/file_index_mq163.md](../docs/file_index_mq163.md)|活动索引。本文件列出本轮文件、来源与用途。|
