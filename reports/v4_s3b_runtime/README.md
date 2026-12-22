# SpatialFrame v4 S3b · SymPL 单例端到端验证

用途与读法。本页说明本地适配的作者实现能否走完整条推理路径、如何复核单例和后续怎样计分。分数表仅能由实际完成的基准运行生成。

## 本次实测

**作者示例的六次 Qwen2.5-VL-7B 调用已跑完。** 输入来自固定提交中的 [run_sympl.py](https://github.com/AIRLABkhu/SymPL/blob/384c75d0219dfaaf33280e01ebe5f0d2e19eeed3/run_sympl.py) 和 demo/image1.jpg。问题要求判断站在蓝色长袖男孩的位置、面朝他的朝向时，白衣男孩在自己的哪一侧。只向流程传入题干、原图，任务类别由模型预测。推理未使用 v3 感知缓存、文件路径、选项列表、来源标识或答案。

| 环节 | 实测结果 |
|---|---|
| 实体提取 | 识别出蓝色长袖男孩、白衣男孩 |
| 参考人选择 | 蓝色长袖男孩 |
| 问题分类 | left_right |
| 参考人框精修 | 5 个候选，模型选 0，框为 [131, 75, 295, 372] |
| 目标框精修 | 5 个候选，模型选 0，框为 [289, 99, 445, 372] |
| 画布读取 | 红点落在黄色区域，输出 Left |

![Qwen 实际读取的符号画布，红点在左侧黄色区域](layout.png)

作者代码使用 30 像素外扩裁剪制作候选拼图，选中后以原框进行深度和朝向估计。相机估计焦距 471.21 像素。参考人三维位置约为 (−0.087, 0.102, 1.142)，目标为 (0.310, 0.205, 1.493)。同一场景下，将目标相对于参考人的位移投影到右轴上，连续解析方法也返回 Left。两个输出共享观测，不能视为两份独立证据。

[单例记录](demo.json) 含实际回答、每次调用的文本与图像摘要、选框、几何、初始化开销及预测时间。验收检查了原始问题与图像、参考人、方向单位长度、三维位置、两个候选选择以及最后一次调用的 RGB 摘要与保存的 512×512 画布是否一致。CPU 单例初始化及校验 135.54 秒，完整预测 186.89 秒。单例无独立金标，不能给出准确率、GPU 时延或 SOTA 结论。

## 与作者发布版的差异

1. 固定 [SymPL 检测文件](https://github.com/AIRLABkhu/SymPL/blob/384c75d0219dfaaf33280e01ebe5f0d2e19eeed3/sympl/vision_modules/detection.py#L356-L375) 第 367 行存在未配对的三引号，未经处理会触发 SyntaxError。本地仅在校验归档后于内存清除这行孤立的分隔符，保留两次提示赋值，实际使用后一个提示。关闭用模型返回的名词作文件名的调试写图。未修改上游文件。
2. 通过 AST 加载原控制器及使用的函数，省去未调用的 SAM 分割和三维可视化依赖。仅替换模型初始化、资源定位和设备设置，另加调用记录。执行作者的实体提取、参考人选择、类别选择、候选精修、取点、投影、抽象、分区、绘图和最终回答映射。保留解析重试和候选编号选择逻辑。
3. [上游文件及权重](../v4_s3_sympl/assets.json) 已固定。GroundingDINO 使用本地 BERT 配置与词表，语言编码器的实际参数来自 Swin-T 检测权重，加载时拒绝任何缺失参数。Depth Pro 使用 Apple 权重，Orient Anything 使用 croplargeEX2 的 722 维头。另核验 Qwen、DINOv2 的本地快照。独立目录使用 [依赖记录](dependencies.json)，避免替换项目主环境。
4. CPU 例子使用 float32 的 Qwen 和 Depth Pro。正式单卡入口按作者配置使用 Qwen 自动精度和 float16 Depth Pro。当前未编译 GroundingDINO 原生 CUDA 扩展，GPU 入口调用其仓库提供的 PyTorch 可变形注意力实现。已检查该函数在 CPU 的采样形状与数值，尚未验证其 CUDA 表现、峰值显存及与编译扩展的数值一致性。上述差异必须随将来结果披露。

## 待测分母

[输入核验](inputs.json) 逐一解码 937 个不同图像文件对应的 1,039 题，复核哈希、题干实体、题型和原始答案顺序。输入审计不打开标签。依照[补充材料 B.2](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Jang_Keep_it_SymPL_CVPR_2026_supplemental.pdf) 重建 344 道可见性提示，其余问题沿用原题。未取得作者全部加工后的题目和清单，保留协议重建标记。

| 3DSRBench 真实图像 | 全量 | 排除 MirrorQA 训练像素重叠 |
|---|---:|---:|
| 左右 | 349 | 347 |
| 可见性 | 344 | 340 |
| 朝向选择 | 346 | 342 |
| 合计 | 1,039 | 1,029 |

正式运行入口保持全量顺序，单卡逐题记录真实调用和耗时。评分入口验证运行范围、代码、快照、图像、提示和输出哈希，拒绝示例、重复、漏项和未封存结果。对给出相同预测场景的解析几何也计分，另报共同有答案的子集。解析器使用模型提取的实体和类别，朝向选择按去冠词和统一大小写后的唯一名称匹配，不做模糊补答。失败计入完整分母。两方法共享前段处理，当前只计完整流程时间，不能把解析分支称为已做等成本验证的独立 Agent。

## 复核与后续运行

在 NAS 项目工作树运行。S3a 的冻结范围和模型根目录继续沿用。当前主机已有隔离依赖 /tmp/sf4s3b/deps 和 /tmp/sf4s3/deps，以及临时 libGL 目录 /tmp/sf4s3/gl/usr/lib/x86_64-linux-gnu。跨机时在 spatialframe 环境上另建依赖目录，用 pip install --target 新目录 --no-deps -r scripts/v4_s3b_requirements.txt 安装，确保 libGL.so.1 可解析。BERT 的配置和词表如缺失，prepare 命令加 --fetch。模型权重不随 Git 分发。

```sh
conda activate spatialframe
export PYTHONPATH=src:scripts:/tmp/sf4s3b/deps:/tmp/sf4s3/deps
export LD_LIBRARY_PATH=/tmp/sf4s3/gl/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1
W=/root/nas/model/sympl_v1
T=artifacts/runs/20261221T163303Z_pengxingchen-91_v4_s3_sympl
U=artifacts/runs/$(date -u +%Y%m%dT%H%M%SZ)_$(hostname)_v4_s3b_sympl
mkdir "$U"
python -B scripts/v4_s3b_prepare.py "$W"
python -B scripts/v4_s3b_verify.py inputs "$W" "$T" "$U/inputs.json"
CUDA_VISIBLE_DEVICES='' python -B scripts/v4_s3b_run.py demo "$W" "$U/demo1"
python -B scripts/v4_s3b_verify.py demo "$W" "$U/demo1" "$U/demo.json"
python -B -m unittest discover -s tests -p test_v4_s3b.py -v
```

以下两条为尚未执行的正式入口。只在 gpuq 分配的单卡作业内执行第一条。第二条使用完整输出目录离线评分。中断时保留目录并换用新目录完整重跑。

```sh
python -B scripts/v4_s3b_run.py benchmark "$W" "$U/real" --scope "$T"
python -B scripts/v4_s3b_score.py "$T" "$U/real"
```

S3a 的四条件视觉对照保持原来的冻结环境，避免混入 S3b 的隔离依赖。需要完成全量 GPU 结果、空间专用模型和几何 Agent 等对照，再讨论论文主张。
