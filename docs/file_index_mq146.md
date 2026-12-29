# MQ146 · 原题单卡推理文件索引

本页连接公开的推理入口、协议与运行证据。执行前参照[使用说明](../reports/mq146_job/README.md)准备对应版本的本地依赖。

## TASK-MQ146 · 单卡原题推理与交付 · 2026-12-29

- [结果与复现](../reports/mq146_job/README.md)区分训练档案回放、设备短测和待交付的正式运行。[预设方案](../reports/mq146_job/protocol.md)规定范围、分批及停止条件。
- [mq146_freeze.py](../scripts/mq146_freeze.py)按 MQ139 无答案清单、MQ141 训练排除表、MQ144 费用和本地图片索引生成两份私有输入和[数量及摘要](../reports/mq146_job/manifest.json)。
- [mq146_run.py](../scripts/mq146_run.py)校验运行环境，并按阶段串行产生姿态、逐类别检测记录、深度及三个模型的原始分数。
- [mq146_review.py](../scripts/mq146_review.py)核实输入、模型、逐题费用和解码，保留完整原序与循环提交，生成无答案摘要。可单独回放历史档案。
- [mq146_job.sh](../scripts/mq146_job.sh)从本地配置接收七个路径参数，按模式进行 CPU 核验、训练短测或完整单卡推理。[设备短测汇总](../reports/mq146_job/smoke.json)只含实际计量和覆盖。
- [test_mq146_job.py](../tests/test_mq146_job.py)通过 unittest 运行，合成测试覆盖顺序、身份绑定、模型设置和中途失败。
