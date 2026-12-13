# FrameGuard R1 双参考系开封计分

用途：复核冻结预测在官方划分、P5-312 全集与 R0 已覆盖共识子集上的表现。逐题分母、逐种子命中数、全部策略、纠错与致错数及来源簇区间见 [metrics.json](metrics.json)，独立核对回执见 [independent_recount.json](independent_recount.json)。

## 核心结果

P5-312 使用与 P6a 相同的 312 对、233 个来源簇和 Gemini 单模型标签。4B、9B 的 R1 身体题得分与 Init 一致，画面题分别提高 32.59、31.73 个百分点。两题全对率的提升主要出现在人体左右标签异侧的 137 对。官方 dev、test 的每个循环预测均与 Init 相同。[P6a 原表](../paper_p6_mechanisms/README.md)

下表准确率为三个种子的均值（%），Δ 为 R1 相对 Init 的百分点差。表内这两种方法的 Vanilla 与 Circular 结果逐项相同。Vanilla 取原始选项顺序；Circular 要求所有物理循环都正确。both、same、opposite 均要求同图两题全对。

|基准|题或对|来源簇|4B Init|4B R1|4B Δ [95% CI]|9B Init|9B R1|9B Δ [95% CI]|
|---|---:|---:|---:|---:|---|---:|---:|---|
|dev|556|553|85.55|85.55|+0.00 [+0.00, +0.00]|87.11|87.11|+0.00 [+0.00, +0.00]|
|test|1107|1099|85.03|85.03|+0.00 [+0.00, +0.00]|85.73|85.73|+0.00 [+0.00, +0.00]|
|P5-312/body|312|233|66.56|66.56|+0.00 [+0.00, +0.00]|63.89|63.89|+0.00 [+0.00, +0.00]|
|P5-312/screen|312|233|48.50|81.09|+32.59 [+25.89, +38.82]|51.18|82.91|+31.73 [+24.81, +38.03]|
|P5-312/both|312|233|25.64|54.59|+28.95 [+22.43, +34.87]|26.28|54.70|+28.42 [+22.51, +34.23]|
|P5-312/same|52|44|51.28|53.85|+2.56 [-5.77, +11.30]|44.23|51.28|+7.05 [+1.36, +14.29]|
|P5-312/opposite|137|93|12.65|73.24|+60.58 [+52.20, +68.77]|14.60|75.18|+60.58 [+52.35, +68.79]|
|consensus_covered/body|143|123|61.77|61.77|+0.00 [+0.00, +0.00]|66.43|66.43|+0.00 [+0.00, +0.00]|
|consensus_covered/screen|228|185|52.49|81.58|+29.09 [+20.79, +36.71]|59.21|85.09|+25.88 [+17.34, +33.63]|
|consensus_covered/pairs/body|101|91|57.43|57.43|+0.00 [+0.00, +0.00]|64.03|64.03|+0.00 [+0.00, +0.00]|
|consensus_covered/pairs/screen|101|91|54.46|77.56|+23.10 [+11.44, +34.30]|60.07|80.20|+20.13 [+7.98, +31.29]|
|consensus_covered/pairs/both|101|91|30.36|46.86|+16.50 [+6.46, +26.47]|39.27|54.13|+14.85 [+5.00, +24.84]|
|consensus_covered/pairs/same|62|59|34.95|41.40|+6.45 [-2.78, +16.11]|40.86|42.47|+1.61 [-7.41, +10.93]|
|consensus_covered/pairs/opposite|39|35|23.08|55.56|+32.48 [+14.41, +50.01]|36.75|72.65|+35.90 [+18.41, +53.79]|

### 与 P6a 及冻结路由工作点的同分母配对比较

P5-312/both，Vanilla。纠错与致错按种子 20261125、20261126、20261127 排列。每次对 source_group 有放回抽样，策略和种子共享抽中的来源簇，按抽中簇的实际样本数计算差值。2,000 次，种子 20260920，取第 2.5 和 97.5 百分位。

|规模|策略差|Δ pp [95% CI]|W→R|R→W|
|---|---|---|---|---|
|4B|Init minus R-Marked|-14.21 [-18.87, -9.46]|[15, 13, 18]|[58, 51, 70]|
|4B|FrameGuard-R1 minus R-Marked|+14.74 [+9.22, +19.66]|[63, 68, 57]|[18, 14, 18]|
|4B|FrameGuard-R1 minus Init|+28.95 [+22.43, +34.87]|[97, 98, 99]|[9, 6, 8]|
|4B|Balanced-Pareto R1 minus Balanced-Pareto|+13.03 [+9.48, +16.72]|[49, 57, 33]|[6, 6, 5]|
|4B|High-Accuracy R1 minus High-Accuracy|+23.93 [+18.71, +29.47]|[77, 88, 80]|[8, 6, 7]|
|9B|Init minus R-Marked|-18.91 [-24.18, -13.70]|[10, 13, 14]|[70, 76, 68]|
|9B|FrameGuard-R1 minus R-Marked|+9.51 [+4.47, +14.27]|[41, 42, 54]|[14, 17, 17]|
|9B|FrameGuard-R1 minus Init|+28.42 [+22.51, +34.23]|[92, 94, 98]|[5, 6, 7]|
|9B|Balanced-Pareto R1 minus Balanced-Pareto|+10.90 [+7.43, +14.42]|[37, 35, 42]|[3, 4, 5]|
|9B|High-Accuracy R1 minus High-Accuracy|+25.11 [+19.85, +30.46]|[82, 83, 85]|[3, 7, 5]|

## 共识覆盖与 R5 补件

R0 共识标签来自 GPT-4.1 与 Kimi K2.5 的机器共识，排除了 Gemini，保留 evidence_verified=false。单题按题号投影；配对的任一端缺失时，整个配对退出全部配对指标。以下子集相互重叠。

|共识集合|covered_n|missing_unforwarded_n|total_r0_n|
|---|---:|---:|---:|
|consensus_covered/body|143|31|174|
|consensus_covered/screen|228|55|283|
|consensus_covered/pairs/body|101|20|121|
|consensus_covered/pairs/screen|101|20|121|
|consensus_covered/pairs/both|101|20|121|
|consensus_covered/pairs/same|62|11|73|
|consensus_covered/pairs/opposite|39|9|48|

400 张候选图中有 88 张、176 题留待 R5 物理前向。逐个共识集合的缺失题号或配对双端题号保存在 metrics.json 的 coverage 下各自的 missing_members，候选全集缺失题号在 missing_candidate_ids。R5 补齐并封存后再评 R0 全集。[R0 定义与封存](../v2_r0_readiness/README.md)

## 封存、复现与交付

使用最终盲运行 v2_r1_20261213T123927Z_pengxingchen-91，盲预测源码基点 cc494e04，开封工作从 01f06066 开始。开封前逐文件验证原封存及解析器 SHA-256，封存和解析器指纹分别为 `539dc02c41e0a9b3d941bcbde7ce4b890a8604ea1e848fec87816a043811bf0f` 和 `9f41605deb417f3d247eecd554637553d8987400d98fb52bca32c881cff82568`。原盲运行保存在 NAS，Git 保存协议、封存清单和本次评分。死区沿用 0.04 / 0.08。312 道画面题中 215 题使用几何，97 题回退。两个规模、三个种子合计核验 13,722 个题级向量组。[协议](protocol.json) · [盲封存](seal.json)

从项目根目录执行，输出到新临时目录。此过程使用 CPU，新增 GPU 前向与外部模型 API 调用均为零。

```sh
export TMPDIR=/tmp PYTHONPATH=src:scripts CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1
RUN=artifacts/runs/v2_r1_20261213T123927Z_pengxingchen-91
OUT=$(mktemp -d)
conda run -n spatialframe python scripts/v2_r1_evaluate.py grade "$RUN" "$OUT/metrics.json"
conda run -n spatialframe python scripts/v2_r1_recount.py "$RUN" "$OUT/metrics.json" "$OUT/independent_recount.json"
conda run -n spatialframe python -m unittest discover -s tests -v
```

全量单测 573/573 通过，0 失败、0 错误、0 跳过。[本阶段全量单测](unittest.log) · [R0 补测记录](r0_unittest.log)
