# R3 抗噪双流证据微调

用途：记录训练语料、真实 GPU 冒烟与正式训练状态，供执行和交接核对。

2026-12-14 北京时间，主控 pengxingchen-91。当前作业 `20261213T175951Z-91-ac425705` 在 93 节点单张 RTX 4090 运行，使用共享 NAS 目录 `artifacts/runs/v2_r3_20261213T175950Z_pengxingchen-91`。三份种子监督清单使用相同的 2,247 个训练 ID，每题两次不同的循环排列，逐文件指纹见 [协议](protocol.json)。每种子原图 1,348 次、清洁 1,573 次、翻转 450 次、错框 449 次、边界 674 次。三种子清洁观察中有框且没有提议的样本分别为 500、479、506 次。

16 步真实冒烟的参数 L1 改变量为 207.114758，248,320 个完整词表 logits 重载差值均为零。smoke 权重独立保留并从内存卸载。正式训练逐种子重新绑定冻结上游适配器。首次启动使用了节点快照内的相对路径，作业 `20261213T175607Z-91-8629237d` 在加载模型前退出。第二次作业 `20261213T175708Z-91-10468b9d` 完成 16 步后触发重载门禁，原运行目录 `artifacts/runs/v2_r3_20261213T175355Z_pengxingchen-91` 保留。当前作业在 FP32 LoRA 注入完成后恢复 safetensors 原始值并逐张量验证。基座下载清单 SHA-256 为 `03d39e462d6120c712c08d9e3a64f2b4826f5ad779699fe85bd850cf1ea035c8`。

训练分布使用本次指令中的 30/35/20/15。公开观察分别来自 P2 与 R2 封存。每种子五折只留出门控拟合，SFT 看过全部训练题。训练数据构造和训练优化均无 dev、test 或 P5 输入。全量正式盲封存后方可计分。全套测试记录见 [unittest.log](unittest.log)。

执行入口为 `scripts/v2_r3_build_data.py RUN`，随后在 gpuq spatialframe profile 中执行 `env TMPDIR=/tmp PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -u scripts/v2_r3_train.py ABSOLUTE_RUN`。成功退出后在主控执行 `scripts/v2_r3_forward_and_gate.py grade RUN` 与 `scripts/v2_r3_recount.py RUN`。当前任务持续监控，Go/No-Go 待定。

主控运行目录中的 control_finish.py 和 control_finish.log 记录队列监控与后处理。适配器和完整 logits 保存于共享 NAS，封存与独立核对成功后，主控写入最终表格并核验远端提交。

三种子正式训练均已通过 [训练审计](training_audit.json)，共计 13,482 次更新。每个种子都从自己的上游权重独立起步，三份适配器分别通过 248,320 个词表 logits 精确重载。
