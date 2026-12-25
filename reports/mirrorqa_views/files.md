# 同步双视角试验文件清单

用途为定位本次公开的代码、复现入口和汇总结果。逐图证据留在研究环境。

- [mq9_fetch.py](../../scripts/mq9_fetch.py) 从固定版本获取姿态、时间表和索引所指定的短片，输出到私有数据目录。
- [mq9_views.py](../../scripts/mq9_views.py) 以轨迹和标定规划机位、检查时间、抽帧，分开保存匿名输入和左右标签。
- [mq8_vlm.py](../../scripts/mq8_vlm.py) 保留既有接口，增加 `--identity-only`，在单图上记录互换配色的得分和隐藏状态。
- [mq9_probe.py](../../scripts/mq9_probe.py) 读取冻结特征和上一轮封存结果，拟合单图、错时和同步读出，进行留人评估与迁移。
- [mq9_audit.py](../../scripts/mq9_audit.py) 复放留人读出，输出额外错时对照、决定变化和固定机位敏感性。
- [mq9_camera.py](../../scripts/mq9_camera.py) 独立核对训练机位覆盖和默认值敏感性。
- [test_mq9.py](../../tests/test_mq9.py) 通过 unittest 检查投影、时间戳、错时边际、梯度、留出隔离和提示兼容。
- [报告](./README.md) 汇总结论及边界。[冻结方案](./protocol.md) 列比较与停止条件。[指标](./metrics.json)、[复核](./audit.json)、[机位统计](./camera.json) 是生成的汇总结果。

复现顺序、输入数据版本和输出约定见[复现说明](reproduce.md)。
