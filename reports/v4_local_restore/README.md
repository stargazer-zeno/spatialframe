# SpatialFrame v4 单机恢复与验收

本文供后续接管和复查使用，记录 2026-12-24 从 `87cacddc` 开始的第二次恢复。先核对范围和缺口，再按需运行下文命令。当前接管机是唯一后续工作机，使用 `research/spatialframe-v4-secondary-20261224T102252Z`。历史回执没有表明四个作业的终态，不连接旧机，不沿用旧作业号。

## 恢复了哪些输入

| 验收对象 | 复核结果 |
|---|---|
| [S0 原始对象](../v3_s0_readiness/protocol.json) | 五个发行源的 29 个固定对象共 7,580,250,850 字节。BLINK 仅含协议指定的三个验证子集。COMFORT 仅含原版。小对象核对 Git blob，LFS 核对 SHA-256，同时检查长度和固定版本。 |
| [MirrorQA](../../data/mirrorqa_dedup_v1/dedup_decisions.csv) | 5,549 个文件名对应 5,518 种字节内容。复用 Git 中 5,470 张图，缺少的 48 种内容来自[官方固定版本](https://github.com/stargazer-zeno/MirrorQA/tree/2b71c2f328d1bdab0179a48114b8d66e2d9b3c21/Dataset/images)。按原始 SHA-256 对应，保留别名。冻结开发和测试集原先分别缺 7 张和 13 张。 |
| MirrorQA 原切分 | 按[最终训练审核](../../data/annotations/native_final_review_v2/manifest.json)与[公开切分](../../data/annotations/native_official_v3/manifest.json)重建训练 2,247、开发 556、测试 1,107 题。训练监督摘要 `15894565`，原种子 20260920 的五折摘要 `afdf0fbc`，均逐字节相符。没有重建原 GRPO 的工具观测。 |
| [S0 生成清单](../v3_s0_readiness/seal.json) | 3DSRBench 与 HSSD 共 6,823 题，BLINK 400，CV-Bench 1,850，COMFORT 12,580。四套公开输入及四套隔离标签分别匹配封存。主表及三份 MirrorQA 切分一共引用 14,848 种图像字节。 |
| [原始图像复核](../v3_s0_readiness/independent_recount.json) | 两个 3DSRBench 归档包含 3,155 张原图，其中 3,153 张被引用。逐图解码后原始索引的 SHA-256 为 `abf9433a9453942211b310cd7f620ea412be482500db918fe4d39fc400ee691f`。核对像素、精确命中题目与来源组后，3DSRBench 排除 20 题，CV-Bench 排除 1 题，其他已核验集合没有新增排除项。 |
| [S3 选题](../v4_github/data/manifest.json) | 原有筛选口径下共 19,540 题。真实 3DSRBench 5,157，HSSD 1,666，BLINK 400，CV-Bench 1,850，COMFORT 9,360，MirrorQA 1,107。排除 21 道训练重叠后剩 19,519。 |
| [S3d 调用计划](../v4_github/data/plan.json) | 从两套原始 CircularEval 表核实 11,686 和 3,532 次轮换，另四集共 25,990 次，合计 41,208 条。重建的六份任务文件逐一通过摘要校验。 |
| [真实输入张量](../v4_s3d_fullscope/processor.json) | 六个集合共七个视图。使用作者固定 Transformers，检查所有选项、图像顺序、视觉 token 与填充，处理器报告逐字节一致。无新增预测、生成、评分或训练。 |

原有 `legacy.jsonl` 同时引用 MirrorQA 与未随 Git 同步的 P5 资产。迁移入口只接受单独固定的 MirrorQA 测试清单，保留原来排除非测试题与 P5 的逻辑。由历史文件独立约束的三个 SHA-256 如下。

```text
9842cc92ed30500345ef7c3279a55b93b6cc82e0ee147cc51f9ea226ae9073c6  scope/population.json
b36ac00beda08a6b5705ae58372e3b8aed9aa3dd022bcc4fdd9f806aea62ef72  specialist/plan.json
6f31987d8b19185ea8f6ee5d4cd0af112b25ae1a9b2ab500a2c6d0c5ceaaa2b7  processor.json
```

生成器将题干与标签分开保存。恢复标签用于文件完整性与来源核验，未用测试标签调参或决定报告范围。旧的分歧诊断仍按[当时的证据边界](../v4_axis_audit/README.md)解释。

## 模型与软件

- 复用 Qwen3.5-4B `851bf6e8`。两分片与 [Git 清单](../../artifacts/paired_diagnostic_v2/model_manifest.json)一致，738 个张量与索引匹配。已有 LICENSE 文件为 LF，换行规范化后才匹配上游 CRLF。未改动原目录，不能宣称整个目录逐字节相同。
- 复用 Grounding DINO Tiny `a2bb814d` 的八份文件。从[原协议](../../artifacts/fixed_tool_v1/protocol.json)取出清单核对，保存在本机工作区。另取回 RTMW、AP-10K、Depth Anything V2 Small 与 CLIP。ONNX Runtime 1.23.2 在 CPU 读取 RTMW 图，输入为批量 RGB 256×192。
- [SymPL](../v4_s3_sympl/assets.json) 的六份源码包和三个感知权重共 3,914,400,944 字节，另验四份 BERT 配置。S0 的 DepthPro-hf、DINOv2 Large、Orient Anything 共 4,346,354,045 字节。朝向模型 `ronormsigma1` 和 `croplargeEX2`、两种深度权重、两种检测器按各自摘要保留。
- 按[作者实现](https://github.com/johnson111788/SpatialReasoner/tree/adf1c0b7fa8de55f5b4bd5e6210095307f413a7a)与[指定 Transformers](https://github.com/huggingface/transformers/tree/d4a6b4099bc163a44335aca2dd25355fc16fa248)校验压缩包。后端为 4.49.0.dev0，所有 Python 源码的合并摘要为 `8c15d14c` 开头。SymPL 的 24 项历史包版本已逐一对齐。不同环境使用独立进程，未将不同版本混装到共享环境。
- [SpatialReasoner](../v4_s3d_fullscope/specialist_files.json) `7b77d2e6`、Qwen2.5-VL-7B-Instruct `cc594898`、[Qwen3.5-9B](../paper_p4_scale_9b/protocol.json) `c2022362` 已核实元数据并恢复处理器文件。**完整权重待恢复**。前两套合计 33.20 GB，第三套另需 19.33 GB。尚需明确个人可用配额和大规模传输范围，另留缓存、导出与运行空间。共享盘的全局剩余量不能当作个人配额。

## 复现方法

本地实际入口与环境锁见 `artifacts/runs/20261224T105700Z_*_restore/README.local.md`。从仓库根目录启动。先设置三个变量，分别指向持久模型根、版本化数据根和忽略的私有工作目录。脚本保留旧路径默认值。只在空目录或本次已知未完成的同版本目录中重建。已封存的输出换用新的运行目录。

```bash
source scripts/v4_local_env.sh
python -B -I scripts/v4_github_check.py --replay
# 首次恢复才使用下载命令，基于已固定的版本和摘要
python -B scripts/v4_restore_downloads.py "$SPATIALFRAME_ASSETS" "$SPATIALFRAME_MODEL_ROOT" datasets perception sympl
python -B scripts/v4_restore_mirrorqa.py "$SPATIALFRAME_ASSETS" --fetch
python -B scripts/v4_restore_s0.py "$SPATIALFRAME_ASSETS" 3DSRBench BLINK CV-Bench COMFORT --scratch /tmp
# 带 Torch 的 CPU 环境，已有资产时移除 --fetch
python -B scripts/v4_restore_aux.py --fetch
N="$SPATIALFRAME_WORK/rebuilt"
python -B scripts/v4_s3_population.py "$N" --mirror-test
python -B scripts/v4_s3d_circular.py "$N" "$N/circular"
python -B scripts/v4_s3d_specialist.py prepare "$N" "$N/circular" "$SPATIALFRAME_WORK/SpatialReasoner.zip" "$N/specialist"
python -B scripts/v4_restore_check.py "$SPATIALFRAME_ASSETS" --originals --plan "$N"
```

[源归档](../v4_s3d_fullscope/README.md)和本机已有的 Tiny 检测器是上述命令的前置输入。首次安装先核对原始清单，命令没有启动原队列的步骤。网络超时保留 `.part`，只追加符合长度和区间的响应，最终按源摘要验收。BLINK 的初次回执仅字段顺序不同。保留初稿并按历史顺序重建后，五份数据回执与三份感知模型回执均匹配 [S0 封存](../v3_s0_readiness/readiness.json)。正式输入不提交 Git。

## 本机存放与回归

模型位于本机指定模型根，数据目标为指定数据根下的 `SpatialFrame/v1`。由于该数据根不允许当前用户创建子目录，原始数据和衍生物暂存在同盘、仅本人可读的持久目录。真实位置记录在本次运行目录的 `data-root`。本机操作簿提供权限就绪后的归位命令。此次不调整既有目录权限。公开仓库仅保留代码、协议索引与汇总。

标准库自检与 915 题、四策略、3,660 决策回放通过。恢复专项 8 项与 Git 交接专项 6 项通过。全仓 CPU 回归 838 项，833 通过，零跳过，含 v4 全部 178 项通过。其余 5 个历史测试方法报错，计入子测试共有 9 条错误。旧 Fallback 的 `metrics.json` 影响两个论文检查，完整交互式 GRPO 训练清单影响一个 R2 检查。另两个检查先访问旧的 R4 与 v3 S3 绝对路径。Git 保留封存索引，但未带原有 OOF 选择、策略权重和预测矩阵。已检查可访问的版本历史及单独的论文分支。不能凭汇总数字重造这些文件。

完整 P5 原图和分组材料、AV2 原始轨迹与相机输入、COMFORT 扩展版、人工提交、旧检查点、完整感知缓存与未封存的队列结果均不在本次已验收的范围。只在取得可验证的封存时复接历史运行。新实验单独开目录，沿用原评测和人工验收约束。
