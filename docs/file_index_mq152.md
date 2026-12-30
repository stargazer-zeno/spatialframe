# MQ152 · 候选比较试验索引

用途与用法　[项目文件索引](file_index.md)的本轮补充。运行顺序、环境和封存摘要见[报告](../reports/mq152_set/README.md)。逐题数据、检查点、日志和硬件记录只在授权本地目录保存。

- [mq152_inputs.py](../scripts/mq152_inputs.py)　启用，读取 MQ151、MQ69、MQ72 的历史训练档案，输出四个候选面板和 MirrorQA 偏好输入及封存。
- [mq152_controls.py](../scripts/mq152_controls.py)　启用，按输入摘要加载候选，以原折拟合统计对照，保存选择与系数。
- [mq152_net.py](../scripts/mq152_net.py)　启用，供短实验和复算导入，将有掩码的候选变为分数及配对损失。
- [mq152_gpu.py](../scripts/mq152_gpu.py)　启用，由单卡脚本调用，按固定折与种子拟合两种网络，写检查点和密封预测。
- [mq152_pilot.sh](../scripts/mq152_pilot.sh)　启用，读取主机、设备、时间和环境配置，核查空闲卡后在新目录执行试验。
- [mq152_score.py](../scripts/mq152_score.py)　启用，先验证两个预测封存，再按原分母和分组重抽输出统计 JSON。
- [mq152_replay.py](../scripts/mq152_replay.py)　启用，读取输入与检查点，校验摘要并比较 CPU 重算决定和 GPU 封存。
- [test_mq152_controls.py](../tests/test_mq152_controls.py)　启用，unittest 合成检查正负权重、可选动作、跨折隔离和分母。
- [test_mq152_set.py](../tests/test_mq152_set.py)　启用，unittest 合成检查候选身份、交换、损失与检查点。无 PyTorch 时跳过网络部分。
- [protocol.md](../reports/mq152_set/protocol.md)　归档，规定迁移分解、统计对照与训练读出。
- [pilot.md](../reports/mq152_set/pilot.md)　归档，训练前固定结构、优化、三种子与评分顺序。
- [README.md](../reports/mq152_set/README.md)　启用，查看主要开发结论、证据边界及复现命令。
- [results.json](../reports/mq152_set/results.json)　生成，评分汇总的紧凑副本，包含所有种子、分组、动作拆分与原始对照。
