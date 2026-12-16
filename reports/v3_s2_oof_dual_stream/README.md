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
