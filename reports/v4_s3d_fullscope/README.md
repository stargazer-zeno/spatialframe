# SpatialFrame v4 S3d · 联合选框能否改善空间判断

2026-12-22，pengxingchen-91。这份开发报告比较固定观测下的选框、相对深度、参考朝向和身体身份读出，并记录空间专用模型的适配状态。表中每个数字都来自本地运行或据其复算。复现命令和未完成项见文末。

## 对论文的判断

**不要把联合选框的总分增长直接解释为身份绑定改善。** 真实图上净多答对 44 题，25 题来自恢复作答，19 题来自共同可答时的净纠错。合成图上净多答对 17 题，但共同可答时净少 5 题。相同机制在两份数据上的收益构成不同。要证明选中了正确实体，仍需独立的实体指向核验。

**优先检验参考系敏感性。** 当问题明确要求朝向推理时，固定相机朝向明显较弱。真实图的 514 对参考系问题中，引入相对深度比使用平面代理只多完整答对 1 对。下一轮把观察者替换、实体替换与无关变换分开，分别报告答案该变和该保持时的双题正确率，并把未返回、共同可答的纠错和致错分账。新图像需独立审核，当前未新增人审证据。现有数据不足以证明优于 SymPL 或达到 SOTA。

## 完整场景评测

[3DSRBench 真实集](https://huggingface.co/datasets/ccvl/3DSRBench) 12 个子类， [HSSD 合成集](https://huggingface.co/datasets/wufeim/3DSRBench_synthetic) 11 个子类。[逐项汇总](scene/scene.json)、[感知与计分审计](scene/audit.json)、[纠错归因](scene/attribution.json)。表内报告正确题数，无法返回、观测缺失和并列一律算错。仅“排重”行按 S3a 规则去掉与 MirrorQA 训练像素重叠的题，未排除所有可能的训练接触。HSSD 两个口径相同。

| 范围 | 分母 | 联合选框 | 独立首框 | 平面代理 | 固定相机 | 水平朝向 | 反向朝向 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 真实全量 | 5,157 | 3,267 | 3,223 | 2,960 | 2,575 | 2,942 | 2,461 |
| 真实排重 | 5,137 | 3,259 | 3,215 | 2,957 | 2,566 | 2,930 | 2,450 |
| HSSD 全量 | 1,666 | 1,010 | 993 | 969 | 807 | 970 | 872 |
| 真实参考系三类 | 1,039 | 763 | 756 | 749 | 385 | 646 | 263 |
| 真实参考系三类排重 | 1,029 | 760 | 753 | 747 | 380 | 639 | 256 |
| HSSD 参考系三类 | 380 | 233 | 220 | 215 | 118 | 218 | 135 |

联合选框在真实全量为 63.35%，排重后为 63.44%，合成全量为 60.62%。参考系三类指他者左右、前后、朝向目标选择。这里使用原生题干和新感知，未执行 SymPL 的可见性改写及最终读图。与 [S3a 固定感知](../v4_s3_sympl/README.md) 可以比较失败类型，不宜将分数差归因于画布。

| 官方大类 | 真实集 | HSSD |
|---|---:|---:|
| 高度 | 294 / 690（42.61%） | 78 / 168（46.43%） |
| 位置 | 1,176 / 1,709（68.81%） | 405 / 632（64.08%） |
| 朝向 | 732 / 1,036（70.66%） | 198 / 328（60.37%） |
| 多物体 | 1,065 / 1,722（61.85%） | 329 / 538（61.15%） |

按同一来源整组重采样 10,000 次，问题等权，给出配对差的百分位 95% 区间。真实集 1,827 组，HSSD 166 组。下列区间均用于开发分析，未作多重检验校正。

* 联合选框相对独立首框在真实集多 0.85 个百分点，区间 [0.47, 1.26]。双方都作答的 4,965 题里，纠正 26 题、新错 7 题。另恢复 46 题，答对 25 题。只对同名复数目标强制选不同框可达 3,234 题，联合选框仍多 33 题。
* HSSD 多 1.02 个百分点，区间 [−0.18, 2.13]。共同作答的 1,592 题里，纠正 10 题、新错 15 题。另恢复 43 题，答对 22 题，失去的 2 题原本也错。允许联合失败时退回独立首框，两套数据都没有增加正确数。
* 真实集参考系三类里，联合方案相对固定相机多 36.38 个百分点，相对平面代理多 1.35 个百分点，后者区间 [−1.80, 4.46]。HSSD 相对平面代理多 4.74 个百分点，区间 [0.81, 8.95]。回答依赖物体朝向，不足以证明深度恢复本身在各类问题上都有增益。

### 镜像配对与选项轮换

原始标注给出 3,364 对，另有真实集 93 题、合成集 2 题无配对，均保留在单题分母。逐对核对来源组、类别、选项顺序和重叠标记。下表要求原图和翻转图都正确，分组依据各自原标注。镜像一致本身不能证明正确。

| 配对范围 | 对数 | 联合选框 | 独立首框 | 平面代理 | 固定相机 |
|---|---:|---:|---:|---:|---:|
| 真实集 | 2,532 | 1,414 | 1,399 | 1,286 | 1,173 |
| 其中答案应改变 | 352 | 186 | 184 | 199 | 64 |
| 其中答案应保持 | 2,180 | 1,228 | 1,215 | 1,087 | 1,109 |
| HSSD | 832 | 429 | 421 | 414 | 370 |
| 其中答案应改变 | 94 | 44 | 43 | 41 | 12 |
| 其中答案应保持 | 738 | 385 | 378 | 373 | 358 |
| 真实参考系三类 | 514 | 329 | 325 | 328 | 177 |
| HSSD 参考系三类 | 190 | 93 | 88 | 85 | 52 |

在真实集要求改变答案的 352 对上，平面代理领先联合方案 13 对。真实参考系三类里，联合相对平面代理纠正 46 对、损失 45 对，差值区间 [−3.30, 3.73] 个百分点。合成参考系三类纠正 18 对、损失 10 对，区间 [−0.55, 9.28]。单题和成对判断支持的结论强度不同。

依据[原始评测](https://arxiv.org/abs/2412.07825)逐行核验 11,686 加 3,532 个官方排列的图像字节、题干、选项顺序及离线答案。几何系统只看无序选项词表，先输出语义再映回对应位置，因此每题循环全对与原序得分相同。共 6,823 次题目决策，没有做 15,218 次独立模型推理。后续带顺序的直答对照必须逐个排列运行。

### 几何假设与失败

公开题干解析为角色和关系，图像与有序去重的实体名集合定义 5,418 个请求。Grounding DINO Tiny 按实体词覆盖的最大分数保留至多三个框，阈值 0.08，同名框抑制阈值 0.65。独立选择取每个角色的第一名。联合选择要求框间 IoU 小于 0.75，并最大化检测分数乘积。对两种策略实际需要的裁剪运行 Orient Anything，共 4,112 个。方向可替换为相机前方、水平符号或反向。

[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) 输出 3,272 张相对逆深度图。框中心 40% 区域中位数为 d，全图中位数为 s。用 z = 1.1s / (d + 0.1s)，焦距近似图像长边，主点取图心。平面代理使用归一化的横纵偏移 x、y 和 1 + y。相机未标定，尺度不能换算成米。分批次、共享观测、两种选框共用裁剪，此处没有端到端等成本时延结论。

真实集未决 146 题，包括深度退化 102、缺框 42、并列 2。HSSD 未决 31 题，包括缺框 25、框冲突 6。[事后退化分析](scene/depth_check.json)发现全部 102 道深度失败来自 63 张中位数为零的深度图，涉及 32 个来源组。仅对这些题替换尺度为正像素中位数，固定原框后恢复 47 题正确，平面回退为 34 题。两方案在 62 道受影响的高度题上都只答对 16 道，仍需检验相机俯仰、遮挡和支撑平面的影响。主表保留原始失败。

### 固定观测后，画布究竟改变了什么

将本轮 1,419 道参考系题的联合选框和三维点送入 [S3a 适配的 SymPL 投影及分区实现](../../scripts/v4_s3_layout.py)。这项追加分析只改变朝向的使用方式和读出。地面几何把朝向投到水平面，完整解析保留俯仰，画布以完整解析所用的朝向和位置渲染，再按可见圆点中心的背景色读出。保留 512 × 512 的 PNG，评分时重绘并逐图校验像素摘要。[逐类结果和校验](scene/canvas.json)中 joint 与 control 分别指比较名称中减号的左项、右项。

| 范围 | 题数 | 有画布 | 地面几何答对 | 完整解析答对 | 分区读出答对 |
|---|---:|---:|---:|---:|---:|
| 真实图 | 1,039 | 1,026 | 763 | 761 | 761 |
| 真实图排重 | 1,029 | 1,016 | 760 | 758 | 758 |
| HSSD | 380 | 368 | 233 | 230 | 230 |

**1,394 张画布上没有出现一次分区读出与完整解析不一致。** 其余 25 题在绘图前因缺框 16、深度退化 6、框冲突 3 而失败，三方均计错。保留俯仰相对地面几何在真实图纠正 1 题、新错 3 题，合成图纠正 2 题、新错 5 题。这个结果只约束当前固定观测与确定性读出。它没有验证 VLM 读图的可靠性，也不能据此断言所有配置下两种方法等价。应把完整控制器、感知质量、几何变换和最终读图分开检验。

## MirrorQA 的提升来自哪里

使用同一套 1,107 题、1,099 个来源组。[原始汇总](body/body.json)、[封存](body/audit.json)、[事后反向对照](body/identity.json)。表内为正确数。候选同分或无返回算错，混合方案有 31 题无唯一答案。二选一和四选一以公开选项数划分。

| 方法 | 二选一 / 829 | 四选一 / 278 | 全部 / 1,107 | 原图和镜像都正确 / 1,107 |
|---|---:|---:|---:|---:|
| 关键点置信度 | 458 | 93 | 551 | 488 |
| 每题都用局部图像匹配 | 496 | 94 | 590 | 474 |
| 姿态几何，无法解析的谓词用置信度 | 559 | 192 | 751 | 699 |
| 姿态几何，无法解析的谓词用局部匹配 | 587 | 192 | 779 | 700 |
| 同一选中的点，按画面左右读出 | 312 | 103 | 415 | 375 |
| 事后把画面左右反过来，保留前后肢 | 501 | 127 | 628 | 未计算 |

混合方案在 501 道无法用已有几何规则解释的题上引入局部图像。总准确率 70.37%，相对几何方案净增 2.53 个百分点，按来源分组配对区间为 [−0.09, 5.06]。纠正 127 题、新错 99 题。二选一为 117 对 89，四选一为 10 对 10。原图和镜像都正确只净增 1 题，107 对 106，区间 [−2.45, 2.62] 个百分点。两张都给出相同身体侧别的数量从 968 降为 907。现有数据不足以支持局部语义提高了稳健性。

**固定选点后，身体身份读出有单独的价值。** 更强的反向屏幕对照也比混合方案少答对 151 题，差值 13.64 个百分点，事后分析区间约 [10.4, 16.9]。四选一中，192 题同时认对左右和前后肢，38 题只认对前后肢，13 题只认对左右，20 题都错，15 题未决。其中 91 题题干显式限制前后肢，混合方案正确 70 题。剩余 187 题正确 122 题。对显式限制的题不能把前后肢选择当作视觉推断成功。反转对照在查看初始汇总后加入，仅用于解释固定选点下的差异。

姿态全部重算。用公开文本判断人或动物及目标部位，选项去序号后只用名称集合。侧别限定触发宽度 66% 的单侧裁剪。人用 RTMW 133 点，动物用 AP-10K 17 点，耳部用眼点近似。根据可见性、高低、弯曲等谓词选择特征，局部匹配用 [CLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/tree/1a25a446712ba5ee05982a381eed697ef9b435cf) 对比原题与各候选邻域。题干词典参考了少量未带标签的公开题目。这批数据此前已用于开发。

镜像诊断重新翻转像素并交换题干左右词，预测交换回原侧别再与原标注比较。标签变换是假设，未逐题人工验收。动物姿态模型的内部翻转增强也可能提高一致性。该列不能视作新增独立测试集。以上实验未用旧版按数据类别路由的缓存，未验证历史系统的所有组件。

## 外部基线与复现边界

[SymPL 固定提交](https://github.com/AIRLABkhu/SymPL/tree/384c75d0219dfaaf33280e01ebe5f0d2e19eeed3) 可取得实现和示例。检查该提交的文件、论文附件说明以及 Hugging Face 数据集搜索结果后，尚未定位到能够核验题目、图像与答案对应关系的 COMFORT#、COMFORT-VI 和 COMFORT-Multi 完整分发包。GitHub API 有请求返回 403，不能依据该错误推断数据不存在。保留 [COMFORT 原版](https://huggingface.co/datasets/sled-umich/COMFORT) 的 [S3c 结果](../v4_s3c_geometry/README.md)，不以原版或自制渲染替代扩展成绩。

[SpatialReasoner 作者代码](https://github.com/johnson111788/SpatialReasoner/tree/adf1c0b7fa8de55f5b4bd5e6210095307f413a7a) 与[权重](https://huggingface.co/ccvl/SpatialReasoner/tree/7b77d2e6968eedbe00fac2191cbe440892d279f1) 固定版本。[文件清单](specialist_files.json) 保存上游文件长度及对象摘要。直答对照可以看到带字母的选项。只有系统消息、图像和公开题目、选项进入模型。计划摘要 b36ac00beda08a6b5705ae58372e3b8aed9aa3dd022bcc4fdd9f806aea62ef72。原题与轮换调用如下。

| 数据集 | 题数 | 含原序的调用数 |
|---|---:|---:|
| 3DSRBench | 5,157 | 11,686 |
| HSSD | 1,666 | 3,532 |
| COMFORT | 9,360 | 18,720 |
| BLINK | 400 | 800 |
| CV-Bench | 1,850 | 3,700 |
| MirrorQA | 1,107 | 2,770 |
| 合计 | 19,540 | 41,208 |

全计划逐项核对了多视图顺序、题干摘要及每一选项的字母和文本回映。前两个集合使用官方轮换，另外四个集合的轮换为本地诊断。模型回答需在末尾给出唯一的 answer 标签，接受字母或唯一匹配的选项文本，歧义、缺失均算错。每题所有轮换全对才计循环正确。--native 只跑原序，不能产生循环成绩。正式入口用单卡、SDPA、批量 3，作者配置为多卡 FlashAttention，批量不同。保留原始生成参数，上限 512 个新 token。没有证明专用模型预训练数据与测评集完全分离。

### 本次实际执行边界

* SymPL 单卡任务 20261222T075921Z-91-0b28f775 在 93 号节点缺少 Matplotlib。补入后 20261222T080126Z-91-c18fcd34 遇到 libGL 要求更高版本的 glibc。两个目录均无逐题预测。换入 Jammy 兼容库后，在 91 号节点隔离解包验证通过，尚未在 93 号节点完成复测。gpuq 的三个启用节点共 16 张卡均显示忙或状态未知，未保留队列或等待器。原版 1,039 题与视觉提示 4,040 次仍待运行。
* 专用模型的原始处理器名在 Transformers 4.50.3 无法加载。改用作者源码后，[处理器检查](processor.json)完成六个集合各一题共七张图的真实张量校验，含 BLINK 两张图的顺序和各题视觉 token 数。权重及其配置保持原样。直答使用本地严格标签解析，未调用上游 VLMEvalKit 的外部判分流程。
* 35 项专项测试和全仓 774 项测试通过。在临时目录重新解包依赖执行上面的离线评分，body、scene、processor.json 与原报告逐字节一致。未更改历史论文和原始预测，不把演示或本地诊断记为正式模型成绩。
* [单例核验](demo.json)记录了 SpatialReasoner 的 24 份文件、729 个张量及两次 CPU 生成。128 token 快速检查没有出现完整答案。将同一示例的上限恢复至 512 后生成 189 个 token，在末尾得到唯一可解析答案，初始化含文件核验 86.33 秒，生成 131.86 秒。示例没有独立金标。未运行 41,208 次正式直答，不能报告专用模型成绩。

## 复核与续跑

运行位于 NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4。完整运行保存在 artifacts/runs/20261222T072837Z_pengxingchen-91_v4_s3d_fullscope。S3a 范围、原始数据、模型和执行环境保留原位。检测、深度、局部匹配使用 spatialframe 环境的 Transformers 5.6.0.dev0，朝向使用 S3b 的 4.50.3，专用模型使用作者 [setup.py 指定的 Transformers](https://github.com/huggingface/transformers/tree/d4a6b4099bc163a44335aca2dd25355fc16fa248)。后者的源码 ZIP 摘要 c82b666734c1412c7f4dc585ecd0cc0411594388707995ac6bba53cb21217cc3。运行时另核验所有 Python 源文件的合并摘要。

用 bash 在工作树根目录执行。先复核已有封存，无需重新调用模型。保留生成目录，重复复核时另建输出路径。

```bash
conda activate spatialframe
export T="$PWD/artifacts/runs/20261221T163303Z_pengxingchen-91_v4_s3_sympl"
export D="$PWD/artifacts/runs/20261222T072837Z_pengxingchen-91_v4_s3d_fullscope"
export W=/root/nas/model/sympl_v1
export SP=/root/nas/model/SpatialReasoner-7b77d2e6
export A=$(mktemp -d)
printf '%s  %s\n' 1e29b75abf0f75f13a23fb716e4d1c07435e1404ff5712020d1de1c8a1412070 "$D/overlay-direct.tar" | sha256sum -c -
tar -xf "$D/overlay-direct.tar" -C "$A"
export PYTHONPATH="src:scripts:$A/sf4s3/deps"
export LD_LIBRARY_PATH="$A/sf4s3/gl/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OA="src:scripts:$A/sf4s3b/deps:$A/sf4s3/deps"
export SR="$A/transformers-d4a6b4099bc163a44335aca2dd25355fc16fa248/src:$OA"
python -B scripts/v4_s3d_body_score.py "$T" "$D" "$A/body"
python -B scripts/v4_s3d_identity.py "$T" "$D" "$A/body/identity.json"
python -B scripts/v4_s3d_scene_score.py "$T" "$D" "$A/scene"
python -B scripts/v4_s3d_attribution.py "$T" "$D" "$A/scene/attribution.json"
python -B scripts/v4_s3d_depth_check.py "$T" "$D" "$A/scene/depth_check.json"
python -B scripts/v4_s3d_canvas_score.py "$T" "$D" "$W" "$D/canvas" "$A/scene/canvas.json"
for name in body scene; do diff -qr "reports/v4_s3d_fullscope/$name" "$A/$name"; done
python -B -m unittest discover -s tests -p test_v4_s3d.py -v
python -B -m unittest discover -s tests -v
```

新运行从空目录 N 开始。以下命令按顺序执行。实际执行中检测进程 39053 和朝向进程 40248 并行，朝向使用 --pid 39053 流式读取，结束后核对全部分片摘要。检测入口绑定 0 至 24 号 CPU，使用前确认资源。宽高分桶和裁剪顺序固定。模型和输入位置详见各脚本头部与运行协议。恢复缺失深度和 CLIP 权重时取消离线设置，两个对应入口支持 --fetch。CLIP 首次传输未通过校验，后来分段下载，每段核对 Content-Range，再按上游对象摘要核验完整文件，保留失败文件。旧 CLIP 权重中多出的两个 position_ids 缓冲区均与当前模型逐值核对。

```bash
export N=$(mktemp -d "$PWD/artifacts/runs/s3d-rebuild-XXXXXXXX")
python -B scripts/v4_s3d_circular.py "$T" "$N/circular"
python -B scripts/v4_s3d_detect.py "$T" "$N/detect"
OMP_NUM_THREADS=6 python -B scripts/v4_s3d_depth.py "$T" "$N/depth"
PYTHONPATH="$OA" OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 python -B scripts/v4_s3d_heading.py "$T" "$W" "$N/detect" "$N/heading"
python -B scripts/v4_s3d_replay.py "$T" "$N" "$N/replay"
python -B scripts/v4_s3d_canvas.py "$T" "$N" "$W" "$N/canvas"
python -B scripts/v4_s3d_pose.py "$T" "$N/pose"
python -B scripts/v4_s3d_patch_assets.py "$N/clip.json"
python -B scripts/v4_s3d_patch.py "$T" "$N/pose" "$N/patch"
python -B scripts/v4_s3d_specialist.py prepare "$T" "$N/circular" "$D/SpatialReasoner.zip" "$N/direct"
PYTHONPATH="$SR" python -B scripts/v4_s3d_processor.py "$SP" "$D/SpatialReasoner.zip" "$T" "$N/direct" "$N/processor.json"
```

对新运行把上方离线评分命令中的 D 改为 N，并使用空的结果目录。新推理的耗时和运行封存会变化，逐题结果需另核。缺少空间模型时在可联网的 spatialframe 环境运行下列下载命令。运行示例前先核对文件和张量，示例只验证模型接线。

```bash
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python scripts/download_model.py --repo-id ccvl/SpatialReasoner --revision 7b77d2e6968eedbe00fac2191cbe440892d279f1 --out "$SP"
PYTHONPATH="$SR" python -B scripts/v4_s3d_specialist.py verify "$SP" "$A/weights.json"
PYTHONPATH="$SR" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 python -B scripts/v4_s3d_direct.py "$SP" "$D/SpatialReasoner.zip" "$A/demo" demo "$W" --full
```

### 单卡任务的复现方式

共享 NAS 存有 overlay3.tar（SHA-256 ba13791cca4106183964822b7075e8464f6ab333b85272c8f03ac403b21d4114）和 overlay-direct.tar。后者包含前者的依赖，并增加作者固定的 Transformers 源码。worker 只在临时目录解包。本地下载并验证 Ubuntu Jammy 签名的包索引，按包摘要提取 libgl1、libglx0、libglvnd0 1.4.0-1。未修改宿主机或节点系统库。

先检查 gpuq resources 和 gpuq jobs，单次只提交一项，确认有空闲单卡且调度器已运行。以下以 93 号节点为例，换用新输出路径。只等待空闲资源最多 60 秒，未开始则取消本人排队任务。不要用部分回答续拼。

```bash
export PROJECT=$(mktemp -d)
mkdir -p "$PROJECT/scripts" "$PROJECT/src/mirrorframe" "$PROJECT/reports/v4_s3d_fullscope"
cp scripts/v4_s3_*.py scripts/v4_s3b_*.py scripts/v4_s3d_{direct.py,specialist.py,circular.py,gpu.sh} "$PROJECT/scripts/"
cp src/mirrorframe/{__init__,scene_queries_v4}.py "$PROJECT/src/mirrorframe/"
cp reports/v4_s3d_fullscope/specialist_files.json "$PROJECT/reports/v4_s3d_fullscope/"
export OUT=$(mktemp -d "$PWD/artifacts/runs/s3d-gpu-XXXXXXXX")
export ARCHIVE="$D/overlay-direct.tar"
export HASH=1e29b75abf0f75f13a23fb716e4d1c07435e1404ff5712020d1de1c8a1412070
gpuq submit --node 93 --min-free-mib 23200 --project "$PROJECT" -- bash scripts/v4_s3d_gpu.sh sympl "$T" "$W" "$ARCHIVE" "$HASH" "$OUT/sympl"
```

首项完成后在原工作树运行 python -B scripts/v4_s3b_score.py "$T" "$OUT/sympl"。视觉对照将提交末段换成 visual "$T" "$W" "$ARCHIVE" "$HASH" "$OUT/visual"，完整后运行 python -B scripts/v4_s3_visual_score.py "$T" "$OUT/visual"。空间专用模型示例为 direct "$T" "$SP" "$ARCHIVE" "$HASH" "$OUT/HSSD" "$D/SpatialReasoner.zip" "$D/direct" HSSD，完整后运行 python -B scripts/v4_s3d_direct_score.py "$T" "$D/direct" "$OUT/HSSD" "$OUT/HSSD-score"。按表逐个数据集执行。三类命令都是可用入口，完成情况以本报告实测记录为准。
