# MQ145 · 原版评测审计文件索引

本页用于从本轮报告定位可公开的代码、测试和汇总。按[复现步骤](../reports/mq145_audit/README.md)使用，原始图文、内部证据与服务器配置由运行环境保管。

## TASK-MQ145 · 直答稳定性与原版评测核验 · 2026-12-29

- [结果及复现命令](../reports/mq145_audit/README.md)说明数值对照、费用和合成验收。[核验方案](../reports/mq145_audit/protocol.md)衔接 MQ144 与 MQ139 的预设规则。
- [mq145_precision.py](../scripts/mq145_precision.py)复核单卡原始档案及 MQ144 读出的[条件统计](../reports/mq145_audit/precision.json)，用原始训练观测重放七方案，生成[精度影响](../reports/mq145_audit/effects.json)。
- [mq145_fees.py](../scripts/mq145_fees.py)用已封存的训练短测图文、工具和真实分数核对逐题费用及两套提交。调用 training 生成[逻辑与实际费用](../reports/mq145_audit/fees.json)。
- [mq145_pairs.py](../scripts/mq145_pairs.py)接收内存中的完整提交、参照行及分组，核对官方计分、共同失分、配对统计和多重比较。此次只用合成参照。
- [mq145_audit.py](../scripts/mq145_audit.py)以冻结的原题元数据和逐题费用验收范围并构造内存测试，生成[原题分布与接口检查](../reports/mq145_audit/audit.json)。
- [test_mq145_audit.py](../tests/test_mq145_audit.py)由 unittest 运行，覆盖四选、空答、分组、精确翻转、费用、失败检测及跨条件改答。
