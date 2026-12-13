# FrameGuard R1 双参考系盲评（部分交付）

用途：核查 CPU 双参考系算子、三种子逐循环预测和全规模评分的输入缺口。具体 NAS 路径及脚本指纹见 [protocol.json](protocol.json)，逐份预测 SHA-256 见 [seal.json](seal.json)。

## 结论

官方 dev、test 的所有样本均解析为身体参考系。4B 和 9B 各三个种子的 R1 与 Init 在每道题的每个物理循环排列上完全相同。由预测相等可直接推出下表中的历史命中数仍然成立，相对 Init 每种子 W→R、R→W 均为 0。R1 评分器尚未读取这些标签。[独立盲复算](independent_recount.json) · [P1 历史计分](../paper_p1_baselines/README.md) · [P4 历史计分](../paper_p4_scale_9b/README.md)

|规模与划分|参考系判为身体 / 其他|逐种子命中（20261125、26、27）|Vanilla / Circular|
|---|---:|---|---|
|4B dev|556 / 0|477、479、471|85.55% / 85.55%|
|4B test|1,107 / 0|934、943、947|85.03% / 85.03%|
|9B dev|556 / 0|484、484、485|87.11% / 87.11%|
|9B test|1,107 / 0|947、949、951|85.73% / 85.73%|

P5-312 的 312 道身体题和 312 道画面题已封存。312 道画面题中，201 个目标框完全位于一侧，14 个跨中线框通过固定死区，33 个跨中线框落入死区，64 题缺有效框。共 215 题使用画面几何，97 题回退标记视图门控。

## 全分母缺口与开封状态

R0 在 400 张候选图上定义共识。P5 原始前向只覆盖其中 312 张，剩余 88 张、176 个题目 ID 列在运行目录的 coverage.json。这是候选母集缺口，实际缺失的共识成员数仍未知。公开输入中只含 72 张 animal4 图，而 R0 的 Screen 共识集含 78 张 animal4 图，足以在不开封的前提下证明至少 6 道必评 Screen 题缺少前向。[R0 分层计数](../v2_r0_readiness/README.md)

在 4B、9B 的三个种子上，独立程序共检查 13,722 个逐题预测向量组，覆盖所有现有官方与 P5-312 端点。全局先封存后开封的条件尚未满足。正式评分、121 对的同侧/异侧准确率、路由工作点收益、P5-312 相对 P6a 的收益及其来源配对区间均待执行。两套统计实现在合成配对样本上验证了全循环命中、错误转换与 2,000 次来源簇配对区间；生产 Bootstrap 执行次数为零。[评分状态](metrics.json) · [独立回执](independent_recount.json)

## 协议与复核

解析器仅接受公开题干与选项。几何提取在本题回执上进行。身体算子沿用 Init 的候选身份、姿态距离及四足中心唯一匹配，边际仅供诊断。画面算子优先使用原图框，后备像素回执核验来源指纹与实际传输尺寸。历史材料缺少独立像素指纹时，本次读取前计算 SHA-256 并绑定到盲封存。工具回执保持机器来源。屏幕死区按授权固定为 0.04（画面中心）与 0.08（相对主体）。训练折按 R0 索引检查，五折均为身体题，没有支持拟合画面死区的训练样本。

从工作树根目录执行。第一条会创建新 run；后续两条读取指定 run 并独占创建结果。既有结果可对照封存 SHA 复核，保留原运行。

```sh
export TMPDIR=/tmp PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES=''
conda run -n spatialframe python scripts/v2_r1_evaluate.py
conda run -n spatialframe python scripts/v2_r1_evaluate.py grade "$RUN"
conda run -n spatialframe python scripts/v2_r1_recount.py "$RUN"
conda run -n spatialframe python -m unittest discover -s tests -v
```

[R0 全绿回执](r0_unittest.log)为 567/567，[本阶段全测](unittest.log)为 573/573，均为 0 失败、0 错误、0 跳过。全程无 GPU 推理和外部模型 API 调用。Git 保存紧凑回执；NAS 保存协议指向的逐题预测、来源指纹和覆盖清单。后续完整计分需要缺失候选上已封存的各规模、种子、循环、公开几何和路由端点（或通过无答案成员索引限定所需补件）。仅按已覆盖交集评价需要另行确认分母。
