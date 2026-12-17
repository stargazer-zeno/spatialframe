# S5 单卡延迟实验 · 容量预检阻塞

用途：记录 Table 6 / Figure 4c 的实际执行状态。复现采样、核对作业或交接时使用本页。

## 实际结果

2026-12-17 UTC，单卡作业 `20261217T094242Z-91-d7d49596` 在节点 93 的 RTX 4090 上完成了设备查询和冻结权重校验。两份语言视觉模型单按每元素 2 字节计，权重已超出整卡显存 **2,735.82 MiB**，因此在模型分配前终止。容量检查未使用题目预测或金标。[设备回执](capacity.json)

| 容量项目 | MiB |
|---|---:|
| RTX 4090 物理显存（nvidia-smi） | 24,564 |
| CUDA 可见总量 / 初始化后可用 | 24,217.31 / 23,829.69 |
| Qwen3.5-4B + Qwen3.5-9B 权重下限 | 27,299.82 |
| 完整模型常驻及执行峰值 | 未测 |

冻结链的局部选择器由 R2 的 `load_stack()` 加载 bf16 Qwen3.5-9B，R5 沿用该入口，S1 在 MirrorQA/P5 上采用二者的观察。降低像素上限和清理激活显存均不能缩小这两套权重。下限还未计入 LoRA、DINO、RTMW、AP-10K、Depth-Pro、Orient-Anything 或激活。实机已校验六份策略权重、selection、LoRA 权重和配置。[R2 采集入口](../../scripts/v2_r2_collect.py) · [冻结感知来源](../../scripts/v3_s1_perception.py)

预热 0/2，完整冒烟 0/3，盲试验 **0/600**。五臂及分参考系耗时、物理加速比、早退一致性、配对区间和准确率–延迟 Pareto 点均待测。未生成正式轨迹、盲封存和独立复算结果。不得用 S4 的理论成本替代 Table 6 或 Figure 4c。

## 已冻结输入

从 9,905 个正式 ID 按指定来源配额抽取，桶内按公开子集的规模用最大余数法分配名额；固定排序后用 20260920 抽取并打乱。共 120 题、118 个来源组，资产逐文件 SHA-256 已验证。[公开清单](sample.json)

| 参考系 | 题数 | 实际来源 |
|---|---:|---|
| F_BODY | 30 | MirrorQA test 20，P5-CrossConsensus body 10 |
| F_CAM | 30 | CV-Bench Relation / Depth / Distance 各 7 / 7 / 6，P5-CrossConsensus screen 10 |
| F_ALLO | 30 | 3DSRBench left / front / facing 各 7 / 6 / 7，COMFORT addressee / intrinsic 各 5 |
| F_XVIEW | 30 | BLINK Multi-view_Reasoning 30，每题两张原图 |

有序记录摘要为 `2b4f20746574272444bd25c9e4e87113e1164707d0d556898a4dc6d8b7f24343`，完整 sample.json 文件摘要为 `95298c39b7073524c4265451b2e3f946c4c11385a9a647b186a8a91d97a7596b`。

## 实现与复现

以下命令从项目根目录使用。RUN 为全新的 NAS 绝对路径，CPU 端激活 spatialframe 并设置 `PYTHONPATH=src:scripts`。当前冻结硬件协议下第二条命令会在容量门限处退出。

```sh
python scripts/v3_s5_latency_probe.py prepare "$RUN"
gpuq submit --project "$PWD" --gpus 1 --min-free-mib 18432 -- env TMPDIR=/tmp PYTHONPATH=src:scripts /opt/conda/envs/spatialframe/bin/python scripts/v3_s5_latency_probe.py measure "$RUN"
```

正式运行目录为 `artifacts/runs/v3_s5_20261217T094151Z_pengxingchen-91`。gpuq 在 `/root/nas/experiments/gpuq/20261217T094242Z-91-d7d49596` 保留源码快照、stdout、提交与终态回执。提交基线为 `02083b1fad08d0ccc0b2740e2e57339e58d6e792`，含当时未提交的预检代码，source.json 文件摘要为 `9dbb728fb181e8c66284b36701414e3c796194bcc60b8a23d95158693370354b`。后续 CPU 实现包含五臂控制器和复算入口，完整 GPU 路径尚未验证。拥有主机 efc06db748fc 上 runner 2457607 和 child 2457609 已退出，无 S5 等待或监控进程。

复算命令为 `python scripts/v3_s5_recount.py "$RUN"`，仅在完整采集后使用。它校验轮转次序、各分项之和和物理短路，按 source_group 配对重采样 2,000 次；封存后才加载历史预测和金标。S4 的 NoEarlyExit 配对使用 S4 已逐题核对等价的 Balanced 准确率。协议变动需要明确记录后另开运行；替换 9B 选择器会改变与 S3 对账的解释，更大单卡会改变硬件口径。

全量 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 655 项，耗时 36.653 秒，日志 SHA-256 为 `e14e0974c8a9051de6b67f4e5942edba4181e3040d2ce7423dcb6649f59ce2b2`。[测试日志](unittest.log)
