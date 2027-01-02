# MQ188 · 第二人的测量与跨人视频验证入口

用途　检验同一套姿态与深度方法能否按人切换冻结参数、在片段边界恢复，并评价第二名参与者的两段新视频。参见[事前方案](protocol.md)、[全体输入](support.json)、[计算一致性](summary.json)、[短批结果](results.json)、[独立复核](check.json)和[后续安排](next.md)。

**第二人的 16 个视图共 32 条膝踝方向，全部通过反射检查，只有 15 条正确。** 其中 8 个视图的两腿同时判错。原二维姿态和深度校正各有 6/8 个时刻在两机位同时判对。新片段没有达到预设幅度的反转或同序样本。跨人反转收益仍然未知。

![两人的膝踝测量误差和双机位判断。第二人的两段均没有高幅度反转。](effects.svg)

## 这批样本能回答什么

以官方训练清单从零起的顺序，复用[首段](../mq186_video/README.md)和[后八段](../mq187_clips/README.md)，再接入第二人的第 30 和 31 段。每个机位分别含 170 和 200 帧，原生 3840×2160，50 Hz，逐帧时间戳相同，距首帧时间误差为零。每段取 0、50、100、150 帧，核对了新抽取的 16 张关节投影图，未发现明显错人或机位错配。只用参考关节像素定位窗口，深度模型看整张图像。每个预测独立使用一个机位与训练时留出该人的参数。

表中分母是时刻数。双端要求左右机位均答对哪只脚更近。四项要求两端相机和身体前后均正确。D 是干净监督结合实际测得的局部符号，R 使用缺失与翻转的期望损失，A 直接读两踝远近。未答计错。全部对照及每人改对、误伤见[计数](results.json)。

|分组|时刻|二维 C|校正 D|期望 R|直接 A|完整参考 D|身体双对|C / D 四项全对|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|首人全部|60|33|24|33|16|48|46|22 / 18|
|第二人全部|8|6|6|6|2|6|5|3 / 3|
|两人合计|68|39|30|39|18|54|51|25 / 21|
|高幅度反转，仅首人|13|2|4|5|3|10|13|2 / 4|
|高幅度同序，仅首人|8|3|2|2|3|6|7|2 / 2|

第二人两端共同可用的 6 个时刻中，D 对 4 个，A 对 2 个。其余两个时刻 A 缺测。D 对 C 在这 8 个时刻没有改对也没有误伤。即使使用完整参考方向，双端总数仍为 6。单个机位的参考版本正确数从 12/16 增至 13/16。多一个机位判对未必能改变双端全对的计数。

两人合计 D 改对 2 个、误伤 11 个，均来自首人。按人等权，首人下降 15 个百分点，第二人持平，平均下降 7.50 个百分点。两人按时刻合计的差值为 −13.24 个百分点，受首人采样量影响。高幅度组全部沿用上轮观测，不能视作独立复现。本次不报告人群置信区间，不据结果调整方法。

## 误差与窗口

第二人的主窗半径 22 像素。16 个视图中双侧全对 7 张，仅右腿错 1 张，双错 8 张。按机位和跨腿窗口交集分层，条件独立时描述性预期双错为 5.14 张。14 张存在跨腿窗口交集，全部双错都在其中。无交集只有 2 张。参考本身左右异号的视图为零。该设计无法识别重叠的因果影响。

改用固定半径 11 像素，保留 27/32 个方向，其中 15 对、12 错，另 5 个缺失。两种窗口都能保留两侧的 12 张图，主窗 4 张双对、7 张双错，半窗 5 张双对、3 张双错。计入全部 16 张，主窗双对 7 张，半窗双对 5 张。维持原窗口。全部 136 张图的 272 条主窗方向保留 250 条，130 对、120 错、22 缺失。

## 输入范围、恢复和核验

- 13 人 390 段 81,097 帧骨架已核实。按原频率抽样 1,814 个时刻，3,628 个视图全部在画面内。二维归一化特征与 MQ184 最大绝对差 8.71×10⁻¹⁴ 以内。该项是全量几何检查。全量图像结果仍待验证。
- 为每个视图预先计算双侧各三种读数的九种组合。只用该人的留出折，8 个预测分差共 261,216 项，GPU 与 CPU 方向零分歧，最大误差小于 9.24×10⁻¹³ 毫米。双缺时的 21,768 个校正分差全部回到 C。此表不含目标、得分或分组。
- 先用 9 段旧深度补齐需要的测量，第 0 段从原始栅格复算半窗。第一次加入第 30 段后正常退出，第二次启动复核收据，跳过全部 10 个已完成片段，只测第 31 段。片段与总收据只在写完后发布。保留未完成目录，恢复时新开尝试。真实演练覆盖段间重启，写到一半与内容损坏使用合成测试。
- 新的 32 次单卡前向分别花费 20.44 和 20.72 秒，两次入口约 54.1 和 56.7 秒。峰值分配 8.47 GiB，保留 13.51 GiB。新增深度及焦距 1,061,691,424 字节。CPU 对新视图从原始栅格复算，封存 11 段判断后再评分。用标定、骨架和归档系数重算 272 个局部参考、272 个目标方向、1,632 个相机判断和按人对照，零分歧。独立评分入口再次复用 11 份预测，结果及复核文件逐字节一致。

## 复现

以 `456e400b3617c0697d6fef87f885414ec2d46d1b` 加本轮代码为计算源。公开文件支持单元测试和从汇总重绘图表。原始帧、模型与历史拟合产物保留在持久盘。需从 [MQ187](../mq187_clips/README.md) 接续官方数据包、已验分段、预训练版本及所有历史收据。视频来源为 [ASPset-510](https://github.com/anibali/aspset-510) 的[公开视频归档](https://archive.org/download/aspset510/aspset510_v1_trainval-videos.tar.gz)。先核对 91 个已验块，按 8 MiB 持久化，最多四个并行请求，失败区间缩小重试。短批在连续前缀读至 227 块时取得所需训练成员。完整流程要比对[官方摘要](https://github.com/anibali/aspset-510/blob/master/src/aspset510/res/checksum.md5)，本报告没有整包完成结论。

使用 Python 3.10.21，开发机 NumPy 2.2.6、PyAV 17.1.0 和 Matplotlib。计算端 NumPy 1.26.4、PyAV 17.1.0、PyTorch 2.6.0+cu124、Transformers 5.14.1。一张 A100 80GB，Depth Pro 版本 `de816c8ce7168afcb231f96d501d72b869d0beda`，种子 20270102，深度 FP32，读出 FP64，关闭 TF32。

RUNS 为历史运行根，RUN 为其下本次新目录，CACHE、STORE、LOCKS 为新建的同级目录。RAW、PARTS、MODEL、GPU_PY、GPU_UUID 同上轮，PREV 为 MQ187 的 video.json。机端运行带 GPU_UUID 的命令。下列顺序复现采用整包核验后再解码。实际短批用独立下载进程和 media 的 --watch 指向其 PID 文件，流式解码已验前缀，后台继续处理后续训练片段。

```bash
set -euo pipefail
umask 077
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$RUN"
python -B -m unittest discover -s tests -p 'test_mq188.py' -v
python -Bu scripts/mq188_data.py "$RUNS" "$RAW" "$RUN/panel"
pin=$(sha256sum "$RUN/panel/seal.json"|cut -d' ' -f1)
python3 -BIu scripts/mq188_fetch.py "$PARTS" "$PREV" "$RUN/archive.json"
python -Bu scripts/mq188_media.py "$RAW" "$PARTS" "$RUN" "$pin" "$CACHE"
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$GPU_PY" -Bu scripts/mq188_bank.py "$RUN" "$pin" "$RUN/bank"
bank=$(sha256sum "$RUN/bank/seal.json"|cut -d' ' -f1)
"$GPU_PY" -Bu scripts/mq188_capture.py "$RUN" "$pin" "$CACHE" "$MODEL" "$STORE" legacy
for phase in first pilot;do
 CUDA_VISIBLE_DEVICES="$GPU_UUID" "$GPU_PY" -Bu scripts/mq188_capture.py "$RUN" "$pin" "$CACHE" "$MODEL" "$STORE" "$phase"
done
gpu=$(sha256sum "$STORE/pilot.json"|cut -d' ' -f1)
python -Bu scripts/mq188_lock.py "$RUN" "$pin" "$bank" "$CACHE" "$STORE" pilot "$gpu" "$LOCKS"
blind=$(sha256sum "$LOCKS/pilot.json"|cut -d' ' -f1)
python -Bu scripts/mq188_score.py "$RUN" "$pin" "$bank" "$LOCKS" pilot "$blind" "$RUN/scored"
score=$(sha256sum "$RUN/scored/seal.json"|cut -d' ' -f1)
python -Bu scripts/mq188_audit.py "$RUNS" "$RUN/scored" "$score" "$RUN/check.json"
python3 -BI scripts/mq188_plot.py "$RUN/scored/results.json" "$RUN/effects.svg"
```

|收据|SHA-256|
|---|---|
|协议|e23c789a2a82fb320054b060346dd0f3a7a875a157f1c60dfcface24e238e105|
|全量几何|492481fac0556588ea499710b125f8c9a6a684764abdc3f015e4553f23dcf146|
|预测表|7d8edd9b9b1499127c3f62a6f4e1dc2d2d44c819b7c7f355fddbc7830983e28b|
|短批图像|ee25e515931a92e1f932614c5b9dea31f7a59384e0d1503ad0674fe550bab66d|
|封存预测|ba206c9e566ba5febf32ef5b9ef2536218130c0ddc7ce1bb500c5da52eb2f1b2|
|短批统计|28fdbda30684de959d5277a28042a46826e913d41cf5fa96d58ebae168b26bfa|

[英文稿](../../paper/human_spatial_v4/cross_person_video.md) · [文件索引](../../docs/file_index_mq188.md) · [下一步](next.md)
