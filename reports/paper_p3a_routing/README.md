# P3a 成本感知工具路由

用途：比较同一冻结回答器上的二动作路由，确定准确率、实际调用和预计资源用量的取舍。dev 与历史 test 的结果用于检验训练集预选的策略。

## 五折选择与冻结

训练集 2,247 题、2,246 个来源组。每个留出折独立拟合题干词及二元词组的 IDF，只用原图循环概率的 margin、entropy、votes、JS、公开题干与选项数计算邻域。每个种子在 24、64、160 个邻居中按九个非负代价下的折外平均净效用选择邻域大小。推理入口不接收来源、金标、类别、side、match 或工具观察。

Skip 使用 SFT-Cyclic，Call 在旧调用题使用增强 Init，在旧跳过题使用封存的强制调用读出（有观察时读取循环标记图，无观察时回退原图）。旧 Init 仅控制对应基线。每次调用的单位代价为 1。对于邻域内的真实收益差，Bernoulli 策略的期望净收益为 p × (平均收益差 − λ)，闭式最优决策为该差值大于零时调用。CE 对相同邻居的净收益正负做加权交叉熵，另列 CE 概率阈值扫点作为预算对齐对照。

训练 OOF 以最高准确率选 High-Accuracy，以相对 Init 准确率下降至多 1 个百分点的最低调用率选 Balanced-Pareto。额外负 λ 是调用补贴，用于展示高调用端，两个代表工作点只从非负成本中选择。

| 工作点 | λ | 训练 OOF 调用 | 训练 OOF 准确率 |
|---|---:|---:|---:|
| Balanced-Pareto | 0.090 | 54.25% | 87.75% |
| High-Accuracy | 0.010 | 67.44% | 88.53% |

以下各点按训练 OOF 调用率最接近预设网格选取，用于展示整段曲线。负 λ 表示以调用补贴展示高调用率区域。

| λ | 训练调用率 | dev 调用率 / 准确率 | test 调用率 / 准确率 |
|---:|---:|---:|---:|
| 0.280 | 19.83% | 27.34% / 75.48% | 26.95% / 77.51% |
| 0.165 | 39.85% | 46.46% / 80.22% | 47.09% / 81.06% |
| 0.045 | 59.90% | 67.33% / 84.65% | 66.21% / 84.07% |
| -0.015 | 79.51% | 86.51% / 85.61% | 86.15% / 85.22% |
| -0.160 | 94.88% | 95.86% / 85.37% | 95.69% / 84.88% |
| -1.010 | 100.00% | 100.00% / 84.77% | 100.00% / 84.55% |

## 评测主表

随机行为每个种子独立按该种子的训练 OOF 调用率做 128 次伯努利重采样。下表列冻结参数的结果，完全按评测集实际调用率匹配的描述性对照另见下节。准确率与每题平均成本均覆盖全分母。

| 划分 | 方法 | 调用率 | Vanilla | Circular | Vanilla 逐种子答对 | 秒/题 | API 请求/题 | API token/题 |
|---|---|---:|---:|---:|---|---:|---:|---:|
| dev | Always-Skip | 0.00% | 65.41% | 65.41% | 359 / 366 / 366 | 0.76 | 0.00 | 0 |
| dev | Always-Call | 100.00% | 84.77% | 84.77% | 470 / 475 / 469 | 34.99 | 2.11 | 18095 |
| dev | Init | 79.44% | 85.55% | 85.55% | 477 / 479 / 471 | 29.57 | 1.71 | 15484 |
| dev | Balanced-Pareto | 61.03% | 83.33% | 83.33% | 465 / 467 / 458 | 23.47 | 1.37 | 11070 |
| dev | Random / Balanced-Pareto | 54.12% | 75.87% | 75.87% | 418.336 / 425.906 / 421.258 | 19.28 | 1.14 | 9804 |
| dev | CE 同 λ / Balanced-Pareto | 3.66% | 67.15% | 67.15% | 366 / 377 / 377 | 1.90 | 0.07 | 768 |
| dev | Entropy / Balanced-Pareto | 63.07% | 83.27% | 83.27% | 461 / 469 / 459 | 22.97 | 1.34 | 11182 |
| dev | Margin / Balanced-Pareto | 61.21% | 83.27% | 83.27% | 463 / 466 / 460 | 23.17 | 1.35 | 10813 |
| dev | CE-budget / Balanced-Pareto | 61.15% | 83.57% | 83.57% | 467 / 466 / 461 | 23.57 | 1.37 | 11108 |
| dev | High-Accuracy | 73.56% | 85.13% | 85.13% | 475 / 477 / 468 | 27.41 | 1.59 | 13911 |
| dev | Random / High-Accuracy | 67.50% | 78.48% | 78.48% | 433.727 / 440.289 / 435.086 | 23.85 | 1.42 | 12222 |
| dev | CE 同 λ / High-Accuracy | 3.66% | 67.15% | 67.15% | 366 / 377 / 377 | 1.90 | 0.07 | 768 |
| dev | Entropy / High-Accuracy | 71.16% | 84.65% | 84.65% | 470 / 474 / 468 | 26.26 | 1.54 | 12751 |
| dev | Margin / High-Accuracy | 70.14% | 84.65% | 84.65% | 470 / 474 / 468 | 25.99 | 1.52 | 12514 |
| dev | CE-budget / High-Accuracy | 72.12% | 84.89% | 84.89% | 473 / 476 / 467 | 26.90 | 1.57 | 13389 |
| test | Always-Skip | 0.00% | 68.71% | 68.71% | 760 / 755 / 767 | 0.76 | 0.00 | 0 |
| test | Always-Call | 100.00% | 84.55% | 84.55% | 925 / 940 / 943 | 35.04 | 2.11 | 18168 |
| test | Init | 80.37% | 85.03% | 85.03% | 934 / 943 / 947 | 29.85 | 1.73 | 15688 |
| test | Balanced-Pareto | 60.67% | 83.26% | 83.26% | 914 / 925 / 926 | 23.31 | 1.35 | 11696 |
| test | Random / Balanced-Pareto | 54.23% | 77.28% | 77.28% | 849.805 / 855.406 / 861.422 | 19.35 | 1.14 | 9849 |
| test | CE 同 λ / Balanced-Pareto | 2.32% | 69.77% | 69.77% | 770 / 769 / 778 | 1.52 | 0.04 | 470 |
| test | Entropy / Balanced-Pareto | 60.37% | 83.32% | 83.32% | 913 / 925 / 929 | 22.19 | 1.28 | 11568 |
| test | Margin / Balanced-Pareto | 60.55% | 83.17% | 83.17% | 917 / 917 / 928 | 23.00 | 1.34 | 11525 |
| test | CE-budget / Balanced-Pareto | 61.61% | 83.62% | 83.62% | 917 / 927 / 933 | 23.62 | 1.37 | 11885 |
| test | High-Accuracy | 73.56% | 84.79% | 84.79% | 929 / 941 / 946 | 27.58 | 1.60 | 14273 |
| test | Random / High-Accuracy | 67.53% | 79.42% | 79.42% | 872.461 / 880.758 / 884.18 | 23.91 | 1.42 | 12268 |
| test | CE 同 λ / High-Accuracy | 2.32% | 69.77% | 69.77% | 770 / 769 / 778 | 1.52 | 0.04 | 470 |
| test | Entropy / High-Accuracy | 69.89% | 84.46% | 84.46% | 925 / 939 / 941 | 26.10 | 1.53 | 13260 |
| test | Margin / High-Accuracy | 69.14% | 84.52% | 84.52% | 925 / 940 / 942 | 25.92 | 1.52 | 13111 |
| test | CE-budget / High-Accuracy | 71.36% | 84.67% | 84.67% | 929 / 937 / 946 | 26.82 | 1.56 | 13764 |

## 同题比较与资源节省

每个来源整体抽取，三个种子共享同一抽样，2,000 次，种子 20260920。下表为 RL 减对照的原序差值。两种冻结动作都融合真实物理循环排列，逐题原序和 Circular 分别判分。各点的两套区间、逐种子计数及错对转换保存在 metrics.json。

| 划分 | 工作点 | 对照 | 准确率差 pp [95% CI] | 错→对 / 对→错（三种子合计） |
|---|---|---|---:|---:|
| dev | Balanced-Pareto | Init | -2.22 [-3.42, -1.08] | 5 / 42 |
| dev | Balanced-Pareto | CE-same-lambda | +16.19 [+12.97, +19.52] | 306 / 36 |
| dev | Balanced-Pareto | CE-budget-rate | -0.24 [-0.66, +0.18] | 3 / 7 |
| dev | Balanced-Pareto | Entropy-rate | +0.06 [-1.20, +1.32] | 31 / 30 |
| dev | Balanced-Pareto | Entropy-accuracy | -1.68 [-2.88, -0.54] | 12 / 40 |
| dev | Balanced-Pareto | Margin-rate | +0.06 [-0.90, +1.08] | 19 / 18 |
| dev | High-Accuracy | Init | -0.42 [-1.02, +0.12] | 2 / 9 |
| dev | High-Accuracy | CE-same-lambda | +17.99 [+14.63, +21.54] | 339 / 39 |
| dev | High-Accuracy | CE-budget-rate | +0.24 [-0.36, +0.84] | 8 / 4 |
| dev | High-Accuracy | Entropy-rate | +0.48 [-0.48, +1.50] | 21 / 13 |
| dev | High-Accuracy | Entropy-accuracy | +0.48 [-0.48, +1.50] | 21 / 13 |
| dev | High-Accuracy | Margin-rate | +0.48 [-0.54, +1.56] | 20 / 12 |
| test | Balanced-Pareto | Init | -1.78 [-2.56, -1.12] | 6 / 65 |
| test | Balanced-Pareto | CE-same-lambda | +13.49 [+11.39, +15.72] | 525 / 77 |
| test | Balanced-Pareto | CE-budget-rate | -0.36 [-0.72, -0.03] | 4 / 16 |
| test | Balanced-Pareto | Entropy-rate | -0.06 [-1.17, +1.09] | 77 / 79 |
| test | Balanced-Pareto | Entropy-accuracy | -1.54 [-2.36, -0.75] | 20 / 71 |
| test | Balanced-Pareto | Margin-rate | +0.09 [-0.66, +0.87] | 46 / 43 |
| test | High-Accuracy | Init | -0.24 [-0.69, +0.18] | 8 / 16 |
| test | High-Accuracy | CE-same-lambda | +15.03 [+12.83, +17.40] | 577 / 78 |
| test | High-Accuracy | CE-budget-rate | +0.12 [-0.24, +0.48] | 12 / 8 |
| test | High-Accuracy | Entropy-rate | +0.33 [-0.27, +0.96] | 28 / 17 |
| test | High-Accuracy | Entropy-accuracy | +0.33 [-0.27, +0.96] | 28 / 17 |
| test | High-Accuracy | Margin-rate | +0.27 [-0.30, +0.90] | 26 / 17 |

按实际调用率对齐时，可在线性混合相邻的冻结阈值后描述同预算差异。等准确率一栏为该对照在冻结阈值曲线上达到 RL 准确率所需的最低调用率，无交点记作“未达到”。这两种对齐仅用于事后比较。

| 划分 | RL 工作点 | 对照 | 同调用率精度差 pp [95% CI] | 对照等精度调用率 |
|---|---|---|---:|---:|
| dev | Balanced-Pareto | Entropy | +0.52 [-0.83, +1.89] | 63.30% |
| dev | Balanced-Pareto | Margin | +0.08 [-0.88, +1.10] | 61.60% |
| dev | Balanced-Pareto | CE-budget | -0.21 [-0.63, +0.21] | 60.06% |
| dev | Balanced-Pareto | Random-matched | +6.08 [+4.45, +7.79] | — |
| dev | High-Accuracy | Entropy | +0.32 [-0.57, +1.28] | 79.86% |
| dev | High-Accuracy | Margin | +0.29 [-0.60, +1.22] | 79.88% |
| dev | High-Accuracy | CE-budget | +0.24 [-0.24, +0.78] | 80.83% |
| dev | High-Accuracy | Random-matched | +5.47 [+4.21, +6.77] | — |
| test | Balanced-Pareto | Entropy | -0.10 [-1.17, +1.04] | 59.75% |
| test | Balanced-Pareto | Margin | +0.06 [-0.68, +0.84] | 60.95% |
| test | Balanced-Pareto | CE-budget | -0.24 [-0.58, +0.08] | 58.77% |
| test | Balanced-Pareto | Random-matched | +4.93 [+3.87, +6.06] | — |
| test | High-Accuracy | Entropy | +0.12 [-0.48, +0.73] | 75.58% |
| test | High-Accuracy | Margin | +0.09 [-0.50, +0.69] | 75.61% |
| test | High-Accuracy | CE-budget | -0.03 [-0.36, +0.30] | 73.09% |
| test | High-Accuracy | Random-matched | +4.37 [+3.58, +5.23] | — |

## 成本口径

dev 复用 P1 每题原图时间、工具采集和标记读出时间。对旧路由未调用的题，尽量使用已保存的真实工具回执；缺失的成本分量以开发集相同选项数及部位兼容性的均值估计，无该层时回退总体均值。test 的耗时、API 请求和 token 均按该开发集分层外推；调用次数与正确数来自实际封存路由。API 请求统计归档工具步骤的尝试回执，缺少尝试列表时取最终回执；token 只计提供方披露的用量。此次重放的商业调用数为零。

- dev Balanced-Pareto 相对 Init 少 18.41 个百分点调用，节省 6.09 秒/题、20.22% API 请求及 4413 API token/题。
- dev High-Accuracy 相对 Init 少 5.88 个百分点调用，节省 2.16 秒/题、6.81% API 请求及 1573 API token/题。
- test Balanced-Pareto 相对 Init 少 19.69 个百分点调用，节省 6.55 秒/题、21.68% API 请求及 3992 API token/题。
- test High-Accuracy 相对 Init 少 6.81 个百分点调用，节省 2.27 秒/题、7.39% API 请求及 1415 API token/题。

dev 的旧 Init 每次物理 API 请求平均披露 9,049 token。不同策略选择的题目不同，资源表逐题累加回执用量。
- dev Balanced-Pareto 的 0.54% 全分母题次需要估计至少一个调用延迟分量。
- dev High-Accuracy 的 0.96% 全分母题次需要估计至少一个调用延迟分量。

## 结果解释

高准确率点在两个划分的来源配对区间都跨过零，观察到的精度损失较小；平衡点节省更多请求，但两个划分与 Init 的差值区间均低于零。训练时 1 个百分点的容忍度没有在留出评测上得到保证。

在相同调用预算下，学习型路由在两个工作点都优于随机；与熵阈值、margin 阈值及预算匹配 CE 的差值区间则均跨零。CE 同 λ 的低调用率来自监督目标：当净收益为正的邻居不足半数时，分类器倾向跳过，即使期望净收益仍为正。预算对齐后，这个差异明显缩小。

- dev 冻结网格中，有 2 个熵阈值点、2 个 margin 阈值点的准确率高于同等或更低调用率的全部 RL 点。RL 对简单阈值未形成严格 Pareto 支配。
- test 冻结网格中，有 12 个熵阈值点、2 个 margin 阈值点的准确率高于同等或更低调用率的全部 RL 点。RL 对简单阈值未形成严格 Pareto 支配。

## 图表与复算

[调用率与准确率](call_rate_accuracy.png) · [平均延迟与准确率](latency_accuracy.png) · [非支配点](pareto_points.json) · [完整指标](metrics.json) · [等预算比较](rate_matches.json) · [逐题记录](questions.jsonl.gz) · [冻结协议](protocol.json) · [独立复算](independent_recount.json)

在 spatialframe 环境设置 PYTHONPATH=src，以新目录作为 RUN，P1、P2 为对应已封存运行目录。命令顺序如下。

~~~sh
python scripts/paper_p3a_policy.py "$RUN" "$P2"
python scripts/paper_p3a_eval.py "$RUN" "$P1"
python scripts/paper_p3a_score.py "$RUN" "$P1" "$OUT"
python scripts/paper_p3a_matches.py "$OUT"
python scripts/paper_p3a_recount.py "$RUN" "$P1" "$OUT"
python scripts/paper_p3a_report.py "$OUT"
~~~

questions.jsonl.gz 的 bits 按 columns.json 顺序从每字节高位到低位解包。分别用 skip 或 call 的原始选项轴预测计算原序与 Circular。折外曲线见 oof.json。解压 policy_bank.json.gz 可恢复协议绑定的训练特征与收益库。
