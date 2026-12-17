# SymGuard S2 双流交叉拟合

用途与使用方式：本目录保存预注册配置及验收报告。运行身份与当前状态见[阶段交接](../../docs/progress.md)。完整图像、权重与逐旋转 logits 存在 NAS 实验目录。

训练语料按 R0 的来源组继承折号。Body 使用原生训练标签，合成题使用缓存的候选框、深度与融合朝向。相机远近比较相机轴深度；他者远近沿用 S1 的地平面投影距离。可见性题测量参考主体的前后半空间，不判定遮挡。跨帧题测量确定性裁剪导致的表观水平角位移。几何派生标签均为机器监督，未获独立人工验证。

从仓库根目录运行以下命令，RUN 为 NAS 上本阶段运行目录的绝对路径。两个模型通过 gpuq 串行占用一张卡。

```sh
python scripts/v3_s2_build_corpus.py "$RUN"
python scripts/v3_s2_build_corpus.py "$RUN" --blind
python scripts/v3_s2_train_and_forward.py "$RUN" Qwen3.5-4B
python scripts/v3_s2_train_and_forward.py "$RUN" Qwen2.5-VL-7B-Instruct
python scripts/v3_s2_recount.py "$RUN" reports/v3_s2_oof_dual_stream
```

最终训练清单为 train_release.json，监督单独存放在 labels_release.json，均由 corpus_release.json 绑定。初筛产生的中间文件只用于生成与审计。最终相机题把 RTMW 手部密集关节与足部、膝、腕等按各自拓扑命名。他者题的每个目标来自参考主体以外的检测实体，主体框之间须不相交，几何分离超过 2.5 个传播标准差。

训练每例每轮取一个随机循环移位，只监督当前移位下的答案字母。盲前向批次遍历该题所有移位；矩阵的列对应当次显示字母。对每行先 softmax，再映射回原选项，取平均概率最大者。完整折与种子的适配器、重载证明和前向回执分别持久化。缺少完成回执的局部文件不能作为验收证据。

训练种子、优化器、封存顺序及 dev 配对重采样口径见 [protocol.json](protocol.json)。S1 的纯画布、SymPL-Det 和 Direct 对照都使用清洁 dev。故障视图保留全部 556 题，并记录干预是否实际改变画布。

## 实测结果

两个基座各覆盖 4,322 条折外记录。下表为对齐循环概率后的池化准确率。

| 基座 | OOF 全部 | Body | Camera | Allo | XView |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 3592/4322 (83.11%) | 1683/2247 (74.90%) | 850/900 (94.44%) | 784/900 (87.11%) | 275/275 (100.00%) |
| Qwen2.5-VL-7B-Instruct | 3515/4322 (81.33%) | 1603/2247 (71.34%) | 851/900 (94.56%) | 786/900 (87.33%) | 275/275 (100.00%) |

开发集每个条件均保留 556 道。同一来源和全部部署种子一起重采样，区间为配对 95% bootstrap CI。

| 基座 | 条件 | 双流准确率 | 对清洁 Direct 差值 [95% CI]，百分点 | 对本模型清洁差值 [95% CI]，百分点 |
|---|---|---:|---:|---:|
| Qwen3.5-4B | clean | 73.92% | +18.53 [+13.76, +23.59] | +0.00 [+0.00, +0.00] |
| Qwen3.5-4B | remove | 65.35% | +9.95 [+5.84, +14.00] | -8.57 [-12.57, -4.49] |
| Qwen3.5-4B | side_flip | 51.80% | -3.60 [-8.47, +1.43] | -22.12 [-28.05, -15.95] |
| Qwen3.5-4B | azimuth_flip | 73.56% | +18.17 [+13.32, +23.14] | -0.36 [-1.32, +0.60] |
| Qwen3.5-4B | wrong_box | 54.74% | -0.66 [-5.63, +4.17] | -19.18 [-24.34, -14.08] |
| Qwen2.5-VL-7B-Instruct | clean | 72.30% | +25.90 [+20.22, +31.79] | +0.00 [+0.00, +0.00] |
| Qwen2.5-VL-7B-Instruct | remove | 53.24% | +6.83 [+2.15, +11.53] | -19.06 [-24.82, -13.69] |
| Qwen2.5-VL-7B-Instruct | side_flip | 28.60% | -17.81 [-23.06, -12.86] | -43.71 [-50.54, -36.87] |
| Qwen2.5-VL-7B-Instruct | azimuth_flip | 72.66% | +26.26 [+20.61, +32.25] | +0.36 [-1.08, +1.80] |
| Qwen2.5-VL-7B-Instruct | wrong_box | 36.87% | -9.53 [-15.16, -4.12] | -35.43 [-41.29, -29.57] |

各基座按种子对 S1 纯画布与 SymPL-Det 的配对差值见 [dev_metrics.json](dev_metrics.json)。
分折、分参考系与故障准确率见 [training_audit.json](training_audit.json)。
实际权重和前向文件摘要见 [seal.json](seal.json)，独立重算覆盖见 [independent_recount.json](independent_recount.json)。
