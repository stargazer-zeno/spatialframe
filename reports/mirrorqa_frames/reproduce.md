# 已知目标与参照切换 P0 复算

用本页定位[主表](README.md)的全部工具、输入和输出。运行前读[方案](protocol.md)。训练数据和机器运行日志不在 Git。使用原始许可和已核对版本，不上传图像或逐题记录。

## 材料和版本

基线 `45cecbf7` 加本次脚本。M 为本地模型根，P 为 [mq8](../mirrorqa_evidence/README.md) 目录，B 为 [mq9 最终试验](../mirrorqa_views/reproduce.md)目录，仅使用 B/pilot 和 B/fixed，R 为 [P0](../mirrorqa_p0/README.md) 目录，W 为新运行目录。D 是 MindCube 的 data 目录，S 是 VISOR 数据子集根。封存路径与摘要不合时独立重建，不能改写旧记录。

- GPU 使用 A100 80GB，Python 3.10.22、PyTorch 2.6.0+cu124、Transformers 5.17.0、Pillow 12.3.0。计划和推理使用相同版本的 Pillow。CPU 分析使用 Python 3.10.21、NumPy 1.26.4、Pillow 10.4.0。实际模型、种子和处理器设置随各自 config.json 保存，权重修订固定在 [REVISIONS](../../scripts/mq10_crops.py)。
- [mq12_frame.py](../../scripts/mq12_frame.py) 核验匿名点、原图和标记图像素，冻结提示，导出单卡 Left / left / Right / right 四项分数。计划 SHA-256 为 `072c704e11a463559faee70fe43493feca5cf9c0382add8d5749c41071daa8a0`。8B 和 4B 各 1,904 次独立前向，分别计入 894,144 个视觉 token，含模型加载的脚本计时 193.6 和 209.3 秒，峰值分配 16.8 和 9.1 GiB。4B 使用 PyTorch 后备算子。两模型串行，不视为正式延迟比较。
- [mq12_read.py](../../scripts/mq12_read.py) 验证两个封存、匹配训练侧别，再计算[分人及条件汇总](frames.json)。[mq12_controls.py](../../scripts/mq12_controls.py) 独立按目标分差检查同答与全对，另计算[事后配对与视角编号规则](controls.json)。
- [mq12_visor.py](../../scripts/mq12_visor.py) 从五份训练多边形及已有 JPEG 复算[覆盖](visor.json)，[可见性说明](visor.md)详列条件。[mq12_inventory.py](../../scripts/mq12_inventory.py) 只读原始 MindCube_train.jsonl 与相关图片，输出[可配对数量](mindcube.json)。不改题，不训练。
- [参考系测试](../../tests/test_mq12_frame.py)、[覆盖测试](../../tests/test_mq12_visor.py)和[原题配组测试](../../tests/test_mq12_inventory.py)核验候选换序、跨机位匹配、参与者、平局、窗口、选项乱序与额外一一对应约束。

## 命令

在仓库根目录执行。下面的 FREE_GPU 应在每个模型运行前根据当前设备状态重新确定。推理输出目录必须尚不存在，完成两模型后再运行计分程序。

```bash
mkdir -p "$W/gpu"
python -B scripts/mq12_frame.py prepare "$B" "$R" "$W/plan"
for model in Qwen3-VL-8B-Instruct Qwen3.5-4B; do
    CUDA_VISIBLE_DEVICES="$FREE_GPU" python -B scripts/mq12_frame.py infer \
        "$B" "$R" "$W/plan" "$W/gpu/$model" --model "$M/$model" --batch 4
done
python -B scripts/mq12_read.py "$P" "$B" "$R" "$W" "$W/frames.json"
python -B scripts/mq12_visor.py "$S" "$W/visor.json"
python -B scripts/mq12_inventory.py "$D" "$W/mindcube.json"
python -B scripts/mq12_controls.py "$B" "$W" "$D" "$W/controls.json"
python -B -m unittest discover -s tests -p 'test_mq*.py' -v
```

两模型原始分数均完成独立复核，重导 frames.json 逐字节一致。VISOR 的集成复算与初次输出相同。专项 36 项通过。全量 907 项中有 9 个旧资产访问错误，与上轮的错误名称及异常行相同。
