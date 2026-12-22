# SpatialFrame v4 S3e · 从最终画布能读出什么

这份报告用于复核图像是否保留了几何关系、模型是否利用了关系，以及读图结果如何影响原题。2026-12-22，pengxingchen-91。沿用已接触的开发数据。[运行前固定的诊断协议](protocol.md)和[逐任务汇总](results/summary.json)可供复算。没有新增独立人审证据。

## 对论文的直接建议

把几何计算、绘图、读图分开消融。固定已有感知，简单的像素规则在全部 **3,376 张最终 PNG** 上都还原了渲染器的分区标签。固定 CLIP 图文匹配器却在 991 组原图与换色图之间一次也没改变选项。这是关于特定读出器的诊断。不能外推到 Qwen 或原版 SymPL 的端到端表现。

优先检验同一张最终画布上，Qwen 比像素规则多改对和多改错多少题。之后再比较完整解析几何。若控制器选错实体，模型即便完美读出圆点，也可能把原题答错。论文需要分别给出几何答案、画布可用率、读出一致率和原题全分母准确率。通过控制实体与朝向，才能区分读图问题和几何问题。

## 纯像素复核

[S3a](../v4_s3_sympl/README.md) 和 [S3d](../v4_s3d_fullscope/README.md) 的分区读出曾使用点心坐标和绘点前的背景。本轮推理只读取 512 × 512 的最终 RGB。先由红点或蓝点的外接范围求中心和半径 r，统计离中心距离在 (r + 1, r + 4] 内的黄黑像素。单点取多数色，双点要求两个多数色相反，选落在黄色区域的点。不读取题号、题干、框、潜在坐标、空白底图或之前的分区答案。评分才把颜色映回实体，双目标题按名称而非原序号核验。S3d 的 498 道双目标题中，282 道的规范词表顺序与原题选项顺序不同，映射已逐一处理。

| 感知和题目范围 | 分区一致 / 已渲染 | 原题答对 / 全部 | 相同观测的连续解析答对 |
|---|---:|---:|---:|
| S3a 缓存位置，真实排重 | 991 / 991 | 754 / 1,029 | 738 |
| S3a 作者取点，真实排重 | 991 / 991 | 743 / 1,029 | 734 |
| S3d 新感知，真实全量 | 1,026 / 1,026 | 761 / 1,039 | 761 |
| S3d 新感知，合成全量 | 368 / 368 | 230 / 380 | 230 |

四行重复使用部分原题，不合并推断。当前画布颜色固定、圆点完整且无损，像素规则针对这个格式设计，未验证 JPEG 压缩、遮挡或其他配色。分区标签由代码生成，100% 的还原率不代表真实空间推理准确率。S3a 在未决题上有不同的回退行为，须参照前一报告分解覆盖差异。

## 原生题上的视觉对照

固定 [CLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/1a25a446712ba5ee05982a381eed697ef9b435cf)，每张图对两个描述打分。原图、4 × 4 网格和标框图都以题干的参考者及目标构造两句关系描述，没有加入标号图例。单点画布对比红点在黄区或黑区的描述，双点画布对比红蓝两点分别位于哪个区域。模型默认缩放和中心裁剪至 224 × 224，最长描述为 39 个 token。固定感知的原问题取自 S3a 的重投影分支。采用作者补充材料对应的可见性改写。这里是零样本图文匹配，和 Qwen 的指令生成及计算成本有差别。

| 输入或方法 | 全 1,029 题，468 来源组 | 共同 991 题，455 来源组 |
|---|---:|---:|
| CLIP 原图 | 559（54.32%） | 531（53.58%） |
| CLIP 网格 | 544（52.87%） | 513（51.77%） |
| CLIP 标框 | 487（47.33%） | 487（49.14%） |
| CLIP 画布 | 435（42.27%） | 435（43.90%） |
| 局部像素画布 | 743（72.21%） | 743（74.97%） |
| 连续解析几何 | 734（71.33%） | 734（74.07%） |

38 道未形成不同目标框的题没有标框或画布，在全量列计错。共同题上，CLIP 画布相对原图改对 246 道、新错 342 道，变化 −9.69 个百分点，按来源组重采样 10,000 次的配对 95% 区间为 [−15.35, −4.29]。原图相对标框为 +4.44 个百分点 [1.83, 7.06]，相对网格为 +1.82 个百分点 [−1.32, 4.94]。不把不同文字描述和不同图像一起变化的结果归为某一单独因素。

## 读出器是否跟随关系变化

对 991 张画布各做四次独立读出。原图和旋转 180° 的目标相同。单点交换黄黑背景，双点交换红蓝点，目标随之反转。双点交换还保持颜色直方图。旋转及换色只用于颜色关系评估，不给变换图赋予新的真实场景标签。

| 读出器 | 原图读对 | 旋转后读对 | 换色后读对 | 两变换后读对 | 原图与换色都对 | 四图全对 |
|---|---:|---:|---:|---:|---:|---:|
| 局部像素 | 991 | 991 | 991 | 991 | 991 | 991 |
| CLIP | 501 | 501 | 490 | 491 | 0 | 0 |

CLIP 的 679 道单点原图都选黄色，312 道双点原图都选蓝点。单独旋转时 991 组均保持原选择，单独换色时 0 组改变。四种输入合计读对 1,983 / 3,964（50.03%）。只看旋转一致率会掩盖这种固定选择。

### 事后检查

[分数与输入核查](results/balance.json)在看到固定选择后追加。每组两条描述的 token 序列均不同。换色后，每组预处理图像至少有 138 个位置发生变化。991 组的两项分差全部发生变化，变化绝对值的中位数为 0.298，原图分差绝对值中位数为 2.008。输入确实变了，分数变化没有越过决策边界。

若用原图分差减去换色图分差再判定原图，读对数为 548 / 991，其中单点 469 / 679、双点 79 / 312。使用旋转对照则为 466 / 991，合并两组分差仅 474 / 991。双次校正后的原题准确数为 490 / 991。该校正增加了模型调用，效果依赖朝向和题型，没有用于替换主表。

## 已做和待做的验证

[主审计](results/audit.json)固定输入、运行代码、权重与记录摘要。预测主运行耗时约 209 秒，包含校验和数据读取。这里不比较各方法端到端延迟。归档中的 clip.jsonl.gz 和 pixels.jsonl.gz 分别为 7,013 次 CLIP 和 3,376 次原画布读出，经解压对照各自的封存摘要。离线评分重新构建全部输入图像和描述。CLIP 全部结果只供开发分析。

[作者示例核验](demo.json)复用了 S3b CPU 单例。最后一次调用的 RGB 与 PNG 一致，模型答案、像素规则和连续解析一致。没有计入基准。新增的 GPU 记录器调用原 S3b 入口，模型预测计时结束后才保存最终图。用原模型实际消费的像素摘要验证存档。没有生成画布或最后未读的题保留失败状态，不额外给模型提供信息。观察器生命周期测试使用构造记录，仅验证程序。尚无 GPU 正式预测。视觉提示计分同时检查每次调用的输入字节、顺序及耗时。

## 复现

先准备 [S3d 记录的 NAS 依赖](../v4_s3d_fullscope/README.md)和 spatialframe 环境。在项目根目录用 bash 执行。使用新的输出目录，已有的预测不重跑。

```bash
conda activate spatialframe
export T="$PWD/artifacts/runs/20261221T163303Z_pengxingchen-91_v4_s3_sympl"
export U="$PWD/artifacts/runs/20261222T065328Z_pengxingchen-91_v4_s3b_sympl"
export D="$PWD/artifacts/runs/20261222T072837Z_pengxingchen-91_v4_s3d_fullscope"
export E="$PWD/artifacts/runs/20261222T085914Z_pengxingchen-91_v4_s3e_readout"
export W=/root/nas/model/sympl_v1
export A=$(mktemp -d)
export ARCHIVE="$D/overlay-direct.tar"
printf '%s  %s\n' 1e29b75abf0f75f13a23fb716e4d1c07435e1404ff5712020d1de1c8a1412070 "$ARCHIVE" | sha256sum -c -
tar -xf "$ARCHIVE" -C "$A"
export PYTHONPATH="src:scripts:$A/sf4s3/deps"
export LD_LIBRARY_PATH="$A/sf4s3/gl/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B scripts/v4_s3e_score.py "$T" "$D" "$E/main" "$A/results"
python -B scripts/v4_s3e_balance.py "$T" "$E/main" "$A/results/balance.json"
diff -qr "$A/results" reports/v4_s3e_readout/results
python -B scripts/v4_s3e_browser.py "$T" "$E/main" "$A/readout.html"
python -B scripts/v4_s3e_gpu_score.py demo "$W" "$U/demo1" "$A/demo.json"
python -B -m unittest discover -s tests -p test_v4_s3e.py -v
python -B -m unittest discover -s tests -v
```

若需要从图像重新生成 CPU 预测，运行以下命令，将评分目录中的输入 "$E/main" 替换为新目录。推理耗时和封存值会随环境变化。

```bash
CUDA_VISIBLE_DEVICES='' python -Bu scripts/v4_s3e_readout.py "$T" "$D" "$A/new-run"
```

### GPU 任务

检查 gpuq resources、gpuq jobs。只有空闲可用单卡时才提交一项，按仓库规则最多等待资源 60 秒。以下以 93 节点为例，在 91 节点的调度器工作时执行。正式 SymPL 任务优先使用带观察器的入口。已封存的完整输出才可用两个评分入口复核。

```bash
export PROJECT=$(mktemp -d)
mkdir -p "$PROJECT/scripts"
cp scripts/v4_s3_*.py scripts/v4_s3b_*.py scripts/v4_s3e_{record.py,gpu.sh} scripts/v4_s3d_gpu.sh "$PROJECT/scripts/"
export OUT=$(mktemp -d "$PWD/artifacts/runs/$(date -u +%Y%m%dT%H%M%SZ)_$(hostname)_v4_s3e-XXXXXXXX")
gpuq submit --node 93 --min-free-mib 23200 --project "$PROJECT" -- bash scripts/v4_s3e_gpu.sh "$T" "$W" "$ARCHIVE" "$OUT/sympl"
```

```bash
python -B scripts/v4_s3b_score.py "$T" "$OUT/sympl"
python -B scripts/v4_s3e_gpu_score.py sympl "$T" "$OUT/sympl" "$OUT/sympl-audit.json"
```

下一项视觉对照仍按 S3d 说明使用 v4_s3d_gpu.sh visual。完成后先执行原评分，再核查图像身份及读出。空间专用模型需按 S3d 说明准备更完整的工作区。

```bash
python -B scripts/v4_s3_visual_score.py "$T" "$OUT/visual"
python -B scripts/v4_s3e_gpu_score.py visual "$T" "$OUT/visual" "$OUT/visual-audit.json"
```
