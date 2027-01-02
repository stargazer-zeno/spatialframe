# MQ186 · 反射前后稳定的膝踝判断也会出错

用途　检查 [MQ185](../mq185_photo/README.md) 中缺失的关键证据。在具有同步图像和三维骨架参考的同一片段，实际的局部深度比较有多少可用，有多少正确？这是首段对齐与可行性试算。参见[事前方案](protocol.md)、[输入核验](support.json)、[全部统计](results.json)和[独立计算](check.json)。

**16 次同侧踝与膝的远近比较中，15 次通过原图与反射一致性检查，其中 9 次正确、6 次错误。** 被过滤的唯一一次判断在原图上是对的。8 个视图中，7 个能同时给出两侧稳定符号，只有 3 个两侧全对。D 和 R 在这 8 个视图均未改变二维相机头的判断。

![局部深度方向正确、错向及缺失数。两机位合计 8 张图，不含达到高幅度标准的反转时刻。](effects.svg)

## 同一动作在两个机位的误差

按官方训练清单排序的第一个片段，左右机位各 188 帧，原生 3840×2160。两路时间戳相同，0 到 3.74 秒，步长 20 毫秒。各取帧号 0、50、100、150，共 8 个视图。不使用中机位。外参变换与内参投影后的归一化坐标与旧版最大差 1.33×10⁻¹⁴。两路 8 张图的局部投影叠图均已目视检查，人物和动作对应。同步核验不能保证每个关节的参考位置精确。

使用三维参考投影到图像上的二维关节定位，模型只接收完整 RGB。按 [MQ183 的主测量](../mq183_signs/README.md)，在膝与踝各取半径 22 像素的窗口中位数。将水平反射后的深度图复原，再对同一位置求同侧踝减膝的深度差。方向一致且非零才保留。

|来源|比较次数|给出方向|正确|错误|缺失|
|---|---:|---:|---:|---:|---:|
|仅原图|16|16|10|6|0|
|要求反射一致|16|15|9|6|1|
|其中左机位|8|8|7|1|0|
|其中右机位|8|7|2|5|1|
|其中人体左腿|8|7|4|3|1|
|其中人体右腿|8|8|5|3|0|

在两侧均稳定的 7 张图中，测得的两腿局部符号始终同号，有 2 张两侧同时错误。参考方向在 8 张图中有 2 张左右异号。各侧膝与踝的窗口在 8 张图里都不相交，但两踝窗口与两膝窗口各有 8 张相交。相邻窗口可能共享像素。这个片段不能分离姿态、机位、取样位置、遮挡或深度估计误差各自的影响。后续检验双侧错误的相关性，不能将两腿按独立观测简单累计可信度。

## 两种次序和覆盖边界

每个视图只用训练时留出该人的那一折。先封存实测方向和连续分差，再引入参考符号进行评价。C 判断右踝是否更近，B 判断右踝沿髋前轴是否更靠前。B 单端 3/8、两端同时正确 1/4。表中四项全对要求相机与身体次序在左右机位全部正确。各方法在所有样本上均给出相机方向。

|相机判据|单端正确 / 8|双端正确 / 4|四项全对 / 4|相对 C 改动的单端数|
|---|---:|---:|---:|---:|
|C 原二维姿态|7|3|1|0|
|D 干净训练，使用实测符号|7|3|1|0|
|R 期望损失，使用实测符号|7|3|1|0|
|S、F、Y、互换腿，各自|7|3|1|0|
|D 仅原图|7|3|1|0|
|A 直接比两踝，反射一致或仅原图，各自|6|2|1|3|
|D 仅把可用符号替换为参考值|6|3|1|1|
|D 提供所有参考符号|6|3|1|1|

A 相对 C 的双端判断改对 1 个时刻、误伤 2 个。校正器即使用参考符号也无法保证改善单样本，参考输入只用作信息充分性的对照。

**本轮不能判断反转任务是否受益。** 左机位相机参考差绝对值为 112.1 至 129.1 毫米，右机位为 7.4 至 29.7 毫米，身体参考差绝对值只有 12.1 至 16.3 毫米。要求两机位的相机与身体差均至少 100 毫米，符合条件的反转和同序均为零。保留既定分组和空分母，未替换样本。以上结果局限于一人一个片段，未评价真实人物定位或问答泛化。

## 核验与成本

单张 A100 80GB 上，初始加载 30.84 秒，16 次前向合计 20.23 秒，加载、推理和写入深度图合计 55.10 秒。整条计算端命令耗时 77.20 秒，包含输入核验、重复解码和收据计算。峰值分配 8.47 GiB、保留 13.51 GiB。原始 8 对深度图和焦距文件合计 530,845,712 字节。

CPU 独立按原始栅格的反向列索引复算 64 个窗口中位数、64 个方向和 32 个跨反射判断，全部一致。双缺条件检查 48 个校正值，全数恢复 C。[计算核对](recount.json)与[评价复核](check.json)覆盖 16 条局部参考、16 个目标次序和 96 个相机判断。首次评价复核因标量类型转换中止，修正复核代码后通过，未更改推理或计分。

## 复算

代码源为 MQ185 `c48e8380e8a5170ca3c7d575c890b32111abf831` 加本轮脚本。公开仓库支持单元测试和从统计重绘，逐帧核验使用历史 [MQ81](../mq81_views/README.md)、[MQ172](../mq172_axis/README.md)、[MQ180](../mq180_frames/README.md) 和 [MQ184](../mq184_noise/README.md) 封存件。复原还需要 [ASPset-510](https://github.com/anibali/aspset-510) v1 的划分、标定和三维包。视频从[训练与验证合包](https://archive.org/download/aspset510/aspset510_v1_trainval-videos.tar.gz)起点按连续 8 MiB 读取，在 48 MiB 后拿到所需机位。每块核对响应区间和长度并记录摘要。取出的视频成员大小分别为 13,593,252 和 17,804,318 字节。此次只核验部分输入。没有下载或校验完整归档。

CPU 和 GPU 环境均为 Python 3.10.21、PyAV 17.1.0。CPU 使用 NumPy 2.2.6，绘制叠图需 Matplotlib。计算端使用 NumPy 1.26.4、PyTorch 2.6.0+cu124、Transformers 5.14.1。种子 20270102。Depth Pro 版本 `de816c8ce7168afcb231f96d501d72b869d0beda`，离线加载，FP32 推理，关闭 TF32。MODEL 为有历史快照清单的版本目录。RAW 为上述三份已核验的原始包目录，PARTS 为持久化的分段目录，RUNS 为既有运行根，RUN 为新目录，GPU_PY 为计算端解释器，GPU_UUID 为已核对的单卡。命令从项目根目录运行，设置 GPU_UUID 的命令需在计算端运行，相关输入目录在两端可访问。

```bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
mkdir "$RUN"
python -B -m unittest discover -s tests -p 'test_mq186*.py' -v
python -Bu scripts/mq186_video.py "$RAW" "$PARTS" "$RUN/video.json"
python -Bu scripts/mq186_data.py "$RAW" "$PARTS" "$RUNS" "$RUN/video.json" "$RUN/panel"
panel=$(sha256sum "$RUN/panel/seal.json" | cut -d' ' -f1)
PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES="$GPU_UUID" "$GPU_PY" -Bu scripts/mq186_capture.py "$RAW" "$PARTS" "$RUN" "$panel" "$MODEL" "$RUN/capture"
gpu=$(sha256sum "$RUN/capture/seal.json" | cut -d' ' -f1)
python -B scripts/mq186_check.py "$RUNS" "$RUN" "$panel" "$gpu" "$RUN/blind"
blind=$(sha256sum "$RUN/blind/seal.json" | cut -d' ' -f1)
python -B scripts/mq186_stats.py "$RUNS" "$RUN" "$blind" "$RUN/scored"
score=$(sha256sum "$RUN/scored/seal.json" | cut -d' ' -f1)
python -B scripts/mq186_audit.py "$RUNS" "$RUN" "$blind" "$score" "$RUN/check.json"
python3 -BI scripts/mq186_plot.py "$RUN/scored/results.json" "$RUN/effects.svg"
```

核对 panel/alignment.png 的两机位与时刻后再运行推理。中断后可以复用已完整核验的分段。模型推理需新输出目录。计时和图像库会影响新收据，应比较解码图像、测量和统计。

|本轮收据|SHA-256|
|---|---|
|协议|7b53b976793c0cbde131fad0e2fcd483ca4af8fe9200e9c91c3f5ac2f656209e|
|视频分段清单|6bae116255c83033a362ab5722ab619fa77f43eccae14a513b77402d306ef17a|
|左机位成员|550510d6a42570e047a2d1b80b5f32e14a23f4040ec05f6c08bb0e0313bbb8b7|
|右机位成员|828fc6ecfd4ff42270de5785ce55e00a40342c57e227efba4a0a5daed4c6a7f5|
|对齐|931816814c708e33a7e2257602518851d2c8daa99db9233070759d8439328a9d|
|图像测量|18cdcacb30e7398129a889b81f60ccdaa5c8ab4658a5d16c5698785fe41d2b34|
|校正分差|cb5226b38a9048e3ee442e897674db83a6788be3999517f6cc743420528e31a4|
|统计|dab6d9c288209b58dd06e5a8f2980a2cc4cab9d71252357af8c81e294aa2893b|

[英文稿](../../paper/human_spatial_v4/video_depth.md) · [文件索引](../../docs/file_index_mq186.md) · [下一步](next.md)
