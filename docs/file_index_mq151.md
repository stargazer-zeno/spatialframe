# MQ151 文件索引

用途与用法　按索引阅读训练协议、复现实验和核对三项补充分析。逐题档案和训练参数仅保留在项目机器上。

## TASK-MQ151 · 空间关系中的手物联合打分与复查价值

- [mq151_data.py](../scripts/mq151_data.py)　启用，供入口核验 VISOR、HICO、MirrorQA 训练缓存，输出候选与分开读取的训练参考。
- [mq151_rank.py](../scripts/mq151_rank.py)　启用，供主程序和三项补充分析将候选偏好拟合成评分器，并给出预测。
- [mq151_stats.py](../scripts/mq151_stats.py)　启用，供评分阶段将配对结果、原分组和费用转为指标、区间及上限。
- [mq151_run.py](../scripts/mq151_run.py)　启用，按报告执行 prepare、predict、score，历史运行输入，生成封存和汇总。
- [mq151_check.py](../scripts/mq151_check.py)　启用，按报告运行，连接已存动作和参考，核对原始计数、整对和费用上限。
- [test_mq151_binding.py](../tests/test_mq151_binding.py)　启用，运行 unittest，以人工合成的小样例验证几何、成组隔离和分母。
- [protocol.md](../reports/mq151_binding/protocol.md)　归档，拟合前固定目标、比较、输入与观察范围。
- [results.json](../reports/mq151_binding/results.json)　生成，主程序输出的完整分组开发结果、上限与对照。
- [robustness.md](../reports/mq151_binding/robustness.md)　归档，规定逐人验证和本域训练复核。
- [robust.py](../reports/mq151_binding/robust.py)　启用，按报告从主档案复核划分与本域训练，生成敏感性结果。
- [sensitivity.json](../reports/mq151_binding/sensitivity.json)　生成，保存逐人、去组和同域学习后的指标。
- [ablation.md](../reports/mq151_binding/ablation.md)　归档，规定冻结及重训的费用对照。
- [cost.py](../reports/mq151_binding/cost.py)　启用，按报告由分割前特征和固定模型生成低费用比较。
- [cost.json](../reports/mq151_binding/cost.json)　生成，保留无分割及原费用的配对结果。
- [budget.md](../reports/mq151_binding/budget.md)　归档，规定 160 次请求的复查价值诊断。
- [route.py](../reports/mq151_binding/route.py)　启用，按报告加载两分支及分组数据，拟合复查价值并封存调用选择。
- [budget.json](../reports/mq151_binding/budget.json)　生成，保留固定开销、按收益选择、简单规则和随机对照。
- [README.md](../reports/mq151_binding/README.md)　归档，主表、证据边界、后续建议和命令入口。
