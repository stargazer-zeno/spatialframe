# 文件介绍与目录索引

用途：按路径定位源文件、数据生成入口和报告；历史资产与现行入口分别标明。

## TASK-MQ144 · InternVL 直答数值核查及原题成本 · 2026-12-29

- [本轮报告](../reports/mq144_precision/README.md)列出观测、资源边界及运行命令。[预设方案](../reports/mq144_precision/protocol.md)说明待做的训练侧单卡对照以及停止条件。
- [mq144_inputs.py](../scripts/mq144_inputs.py)按 MQ91、MQ141 及首次实测档案重建请求顺序，生成私有输入和[批次布局汇总](../reports/mq144_precision/layout.json)。
- [mq144_readout.py](../scripts/mq144_readout.py)核对历史分数，生成[离线统计](../reports/mq144_precision/offline.json)。提供已封存的单卡输出时另算各条件改答及投影差异。
- [mq144_budget.py](../scripts/mq144_budget.py)以真实训练请求校验词元与分块计数，按无答案原题估算费用。生成 [Qwen3.5-4B](../reports/mq144_precision/q4.json)、[Qwen3-VL-8B](../reports/mq144_precision/q8.json)、[InternVL3.5-8B](../reports/mq144_precision/iv.json) 的汇总及本机逐题预算。
- [mq144_probe.py](../scripts/mq144_probe.py)按原始图文输入改变视觉批次、语言批次与末层精度，单卡输出各条件原始分数和计量，待实测。
- [mq144_job.sh](../scripts/mq144_job.sh)读取本机环境与校验清单。用 bash 调用并追加 --check 可仅检查输入，正式任务成功后生成单独的数值报告。
- [test_mq144_probe.py](../tests/test_mq144_probe.py)用 CPU 小模型核对批次拆分、复用、末层捕获和舍入。[test_mq144_diagnostics.py](../tests/test_mq144_diagnostics.py)以合成分数核对间距、平局、比较分母、分组和费用。两者由 unittest 运行。

## TASK-MQ143 · 原题单卡短测与四选接口 · 2026-12-29

- [综合报告与命令](../reports/mq143_slots/README.md)汇总两项独立任务。参照[实测验收](../reports/mq143_slots/smoke.md)、[外部接口方案](../reports/mq143_slots/protocol.md)和[重配对照说明](../reports/mq143_slots/contrast.md)区分证据范围。
- [mq143_smoke.py](../scripts/mq143_smoke.py) 复核已封存的 MQ141 GPU 观测、分数与两套提交，生成[真实运行汇总](../reports/mq143_slots/smoke.json)。
- [mq143_drift.py](../scripts/mq143_drift.py) 追溯已核验短测中的未答、历史变化和策略费用，生成[事后检查](../reports/mq143_slots/drift.json)。
- [mq143_frames.py](../scripts/mq143_frames.py) 从 MQ142 无答案题面生成私有题目清单、分组和[方向检查汇总](../reports/mq143_slots/frames.json)。
- [mq143_shuffle.py](../scripts/mq143_shuffle.py) 对同图方向题进行两种随机重配，生成[可行变换数分布](../reports/mq143_slots/shuffle.json)。
- [mq143_slots.py](../scripts/mq143_slots.py) 接收单图、原题、四个槽位及模型提供器，按原序返回直答或双配色结果、原始分数及费用。
- [mq143_tokens.py](../scripts/mq143_tokens.py) 以训练题清单和本地分词器核验逐槽编码，输出私有模板摘要和长度。
- [mq143_review.py](../scripts/mq143_review.py) 核对模板与七类确定性分数输入，输出[接口核验](../reports/mq143_slots/checks.json)。
- [test_mq143_slots.py](../tests/test_mq143_slots.py) 检查识别范围、分组、全方向变换、渲染、回退、异常及错位保护。
- [test_mq143_smoke.py](../tests/test_mq143_smoke.py) 检查解码、原序费用与外部换序比较。
- [test_mq143_drift.py](../tests/test_mq143_drift.py) 检查旧分数列、四选字母与平局追溯。

## TASK-MQ51 MirrorQA 原图候选局部特征读取 · 2026-12-26

- [方案](../reports/mq51_grid/protocol.md)规定几何可分判据、对照与范围。[实验报告](../reports/mq51_grid/README.md)解释默认和模拟预算下的可分性、模型先导限制与下一步。
- [处理器核验](../scripts/mq51_grid.py)以 MQ47 和 MQ48 的封存及训练图生成私有网格。[局部读取](../scripts/mq51_pool.py)按匿名位置生成插值映射与[分组计数](../reports/mq51_grid/summary.json)。[独立复算](../scripts/mq51_audit.py)以 grid_sample 和模型处理器验证权重、前后置问题及[试跑用量](../reports/mq51_grid/audit.json)。[单测](../tests/test_mq51_grid.py)合成测试坐标、回退分母和位置交换。代码在用，JSON 为生成产物。

## SpatialFrame v4 · 单机资源恢复

- [恢复说明和验收范围](../reports/v4_local_restore/README.md)对应[当前进度](progress.md)。根 README、[迁移指南](next_stage_server_guide.md)、[原始 Git 快照说明](../reports/v4_github/README.md)和[轴向分析资源清单](../reports/v4_axis_audit/resources.md)均标明当前单机分工。历史交接只作溯源。
- 先配置持久模型根、数据根和私有工作目录，再 source [v4_local_env.sh](../scripts/v4_local_env.sh)。[下载与回执](../scripts/v4_restore_downloads.py)从 S0 与 SymPL 固定源按组恢复原始对象，默认每组最多四路，保留连续断点。用[辅助资产脚本](../scripts/v4_restore_aux.py)按摘要核对检测、相对深度、CLIP、姿态和 BERT，显式 `--fetch` 才取缺失项。Tiny 检测器需预置。
- [MirrorQA](../scripts/v4_restore_mirrorqa.py)按原始图像 SHA、来源索引和审核切分重建，输出图像映射、隔离清单及训练监督。[S0 生成器入口](../scripts/v4_restore_s0.py)将已校验数据转成内容寻址图像和四对输入、标签。带 `--originals --plan RUN` 的[完整性检查](../scripts/v4_restore_check.py)读取图像、历史索引和重建目录，复核原图、组排除及任务文件。
- [S3 评测范围生成](../scripts/v4_s3_population.py)可用 `--mirror-test` 单独核验已恢复的 MirrorQA 测试集。用[原轮换核验](../scripts/v4_s3d_circular.py)、[原计划生成](../scripts/v4_s3d_specialist.py)和[处理器核验](../scripts/v4_s3d_processor.py)分别恢复或核对 `scope/`、`circular/`、`specialist/` 和 `processor.json`，均为本地衍生物。
- [视觉控制](../scripts/v4_s3_visual.py)、[SymPL 后端](../scripts/v4_s3b_runtime.py)、[检测](../scripts/v4_s3d_detect.py)、[相对深度](../scripts/v4_s3d_depth.py)、[姿态](../scripts/v4_s3d_pose.py)、[CLIP](../scripts/v4_s3d_patch_assets.py)、[米制深度](../src/mirrorframe/depth_3d_local.py)与[朝向](../src/mirrorframe/orient_3d_local.py)可读取配置的本机路径。原输入身份与历史默认值保留。
- [恢复回归](../tests/test_v4_restore.py)覆盖区间、断点、冲突和标签对齐。[R2](../tests/test_v2_r2_local_stack.py)及[视觉代理](../tests/test_visual_agent_v1.py)的真实分词器、处理器测试支持本机路径。使用 unittest discovery。日志、CPU 环境锁、模型核验和本地入口按批保存在 `artifacts/runs/20261224T105700Z_*_restore/`，见该目录 `README.local.md`。该目录、两类外部资产及临时依赖不入库。

## SpatialFrame v4 · 无金标的前后与左右诊断

- [scripts/v4_axis_audit.py](../scripts/v4_axis_audit.py) 为当前离线入口。用 Python 3.10 与 NumPy 运行并传入新目录，读取 Git-only S2 几何和决策、分组、S3d 预测及 S3h 匿名索引，输出统计与图。可选 `--rows` 生成仅本地的诊断明细。
- [tests/test_v4_axis_audit.py](../tests/test_v4_axis_audit.py) 用 unittest 验证合成边界、重合点、候选极性、并列与篡改、缺答、来源组自举和历史快照。
- [reports/v4_axis_audit/README.md](../reports/v4_axis_audit/README.md) 为本轮分析入口。包含公式、案例、历史成绩与无标签统计的边界和复算命令。
- [reports/v4_axis_audit/data/](../reports/v4_axis_audit/data/) 为上面入口生成的固定输出。stats.json 保存输入摘要、脚本摘要、方向与分层、跨轴差值和区间，disagreement.svg 可离线查看。逐题明细与日志仅留在本机 `artifacts/runs/*_v4_axis/`。
- [reports/v4_axis_audit/resources.md](../reports/v4_axis_audit/resources.md) 为无 NAS 环境的资源分类、依赖和路径适配清单。[research.md](../reports/v4_axis_audit/research.md) 基于 v3 论文和 v4 开发记录，列出尚待验证的研究假说、对照、消融和否证条件。
- 兼容性维护涉及 [v2 路由入口](../scripts/v2_r4_train_and_eval.py) 与[历史交接脚本](../scripts/handoff_native_chain_replication.py)。分别延迟读取 R1、P6 的 NAS 记录，在旧运行库上保持 Linux x86-64 的 pidfd 语义。原有使用方式不变。

## SpatialFrame v4 · GitHub 独立接管

- [reports/v4_github/README.md](../reports/v4_github/README.md) 是当前无 NAS 入口，说明核验、回放、数据范围以及工作分支与 91 的分工。根 README 和迁移指南链接到此处。
- [docs/research_update_20261224.md](research_update_20261224.md) 是 12 月 24 日的研究汇报，区分 v3 成稿和 v4 后续开发实验。
- scripts/v4_github_export.py 仅供生产端在旧封存可用时使用，传入新目录，从 S2、S3a、S3c、S3d、S3e 与 S3g 批次提取紧凑记录，生成 reports/v4_github/data/ 所示文件和 manifest.json。该目录只含 2026-12-24 的固定快照，receipts.json 是四项提交回执的副本。
- scripts/v4_github_check.py 是当前只读自检入口，读取 Git 内清单、压缩数据和历史对照，用 --replay 可从已有几何观测重算四种 S2 决策，输出检查摘要。
- tests/test_v4_github.py 用 unittest 验证回放、摘要、轮换缺失、重复、标签字段和多图顺序。
- reports/v4_s3e_readout/readout.html 是由 scripts/v4_s3e_browser.py 从抽象画布和测量记录生成的离线页面，下载或克隆后打开。

## SpatialFrame v4 · S3 专用模型四集合队列和 BLINK 复算

- reports/v4_s3g_specialist/README.md 为现行复算入口，新增 BLINK 成绩和分母说明。reports/v4_s3g_specialist/BLINK/ 为 S3g 固定脚本读入整套轮换回答、S3c 自然图像几何封存后生成的比较、压缩预测、审计、补分上限与离线图表。
- artifacts/runs/20261224T070828Z_pengxingchen-91_v4_s3_queue/ 为 NAS 运行记录，含 receipts.json、batch.json、每集合 verified.json、评分结果和个人调度器本批命令快照，均在 Git 外。操作顺序和恢复入口见 [进度](progress.md)。

## SpatialFrame v4 S3i · 同一左右题型的角色替换

当前开发入口。见[使用命令和限制](../reports/v4_s3i_spatial/README.md)。AV 为 AV2 开发运行，S 为 S2 运行。

- scripts/v4_s3i_observe.py，传 AV、S 和新目录，核实标记图和检测缓存，测量新裁剪，输出全部有序角色的回答和封存。
- scripts/v4_s3i_score.py，传 AV、S、观测目录、新私有结果目录和新报告目录，回放预测并绑定开发集三维框，生成配对结果、匿名预测及分组盲审清单。
- scripts/v4_s3i_check.py，传 AV、观测目录、私有评分目录、报告目录和新 JSON，用逆旋转和轨迹重新核对预标与双对计数。
- scripts/v4_s3i_review.py，传 AV、评分目录、报告目录、新输出目录及可选的真实人工 JSON，生成离线盲审 HTML 和待办状态。
- tests/test_v4_s3i.py，unittest 发现运行，合成车辆与试题验证方向、角色绑定、计费、分组复核及变换计分。
- reports/v4_s3i_spatial/protocol.md，开发预测前固定的问题范围、几何门槛与比较方式。
- reports/v4_s3i_spatial/README.md，包含方法、试验结果、风险与复现流程。
- reports/v4_s3i_spatial/data/，评分与校核工具生成的统计、证据摘要及匿名语义预测，原图和完整工作资料留在 NAS。

## SpatialFrame v4 S3h · 同题比较与镜像双失

当前开发入口。见[复算命令、图和限制](../reports/v4_s3h_spatial/README.md)。

- scripts/v4_s3h_overlap.py，传 S2 与 S3a 运行和新目录，绑定历史封存和同一批问题，输出多方法、种子及镜像双对结果和压缩索引。
- scripts/v4_s3h_pairs.py，传 S3a、上一步目录及输出路径，按来源核对双对和双失，输出矩阵与区间。
- scripts/v4_s3h_figure.py，传比较报告和新目录，读取配对结果及主表，渲染英文 PDF 与 PNG。
- scripts/v4_s3h_stage.py，传 SpatialReasoner 权重目录和新收据路径，将固定清单文件临时复制到本机内存盘，校验后默认清理，不提交 GPU 作业。
- tests/test_v4_s3h.py，unittest 发现运行，使用合成题和临时文件验证对齐、种子配对、双失分解和安全暂存。
- reports/v4_s3h_spatial/protocol.md，记录已知交集、比较对象、分组及追加分析边界。
- reports/v4_s3h_spatial/README.md，真实图和 HSSD 结果、运行复现与后续启动说明。
- reports/v4_s3h_spatial/ 下 matched、figures、pairs.json、staging.json 为以上入口生成的聚合统计、语义索引、图表和校验收据。大模型、原始生成和前序运行留在 NAS。

## SpatialFrame v4 S3g · 选项次序与解析诊断

当前开发入口。T、C、D 为 S3a、S3c、S3d 运行，见[复现说明](../reports/v4_s3g_specialist/README.md)。

- scripts/v4_s3g_specialist.py，传 T、C、D、专用模型运行、严格评分目录和新目录，校验完整轮换与固定几何，生成两套配对结果和匿名逐题索引。
- scripts/v4_s3g_bounds.py，传 T、D、上一步的目录和新 JSON 路径，按已知错误计算未知回答的补分上限，并按实际展示位置配对。
- scripts/v4_s3g_view.py，传上下限 JSON 和新 HTML 路径，生成可离线切换的题型分数图。
- tests/test_v4_s3g.py，unittest 发现运行，合成选择序列、成组输入和批次信息验证解析、补分上限、位置对齐与计时。
- reports/v4_s3g_specialist/protocol.md，本轮推理开始后固定的补充口径，说明模型、集合和几何对照选择。
- reports/v4_s3g_specialist/README.md，HSSD 诊断、限制、运行记录及后续复算方式。
- reports/v4_s3g_specialist/HSSD/，以上三个脚本生成的封存审计、压缩预测、计分、上下限与图表。原始模型回答仅存 NAS 的上一轮运行。

## SpatialFrame v4 S3f · 真实图控制器、固定视觉提示与 HSSD 直答

当前开发入口。[报告和复现命令](../reports/v4_s3f_sympl/README.md)中 T、D、F 分别表示 S3a、S3d、本轮运行目录。

- scripts/v4_s3f_compare.py，用 T、D、SymPL 权重目录、封存输出和新目录运行，可附加视觉对照。输出同轨迹读出、镜像双对、覆盖和分组区间。
- scripts/v4_s3f_hssd.py，传 T、D、完整直答运行、原始评分和新目录。核查严格解码、轮换和几何对照，另存事后完整选项匹配结果。
- tests/test_v4_s3f.py，unittest 发现执行，使用已核验的示例及合成输入检查颜色、名称、失败、配对、时间与轮换映射。
- reports/v4_s3f_sympl/protocol.md，运行中、查看基准预测前固定的追加分析说明，定义输入校验、范围与解释边界。
- reports/v4_s3f_sympl/README.md，实验解释、限制、资源与复现入口，包含调度器清单传递修正。
- reports/v4_s3f_sympl/ 下生成的 JSON 和 controller、matched、hssd 目录由 S3b、S3a 视觉、S3d 直答、S3e 核验及上述两入口生成，保存评分、封存信息和压缩逐题语义索引。完整原文、图片、日志与模型留在 NAS。

## SpatialFrame v4 S3e · 最终像素与模型读出

当前开发入口。T、D、E 为 S3a、S3d、S3e 的运行目录。详见[复现命令和解释](../reports/v4_s3e_readout/README.md)。

- src/mirrorframe/canvas_pixels_v4.py，由读出和核验脚本调用，接收最终 RGB，返回局部背景票数、颜色答案和测试变体。
- scripts/v4_s3e_readout.py，传 T、D 和新目录，输出三套画布的像素规则答案、原图与变体的 CLIP 得分和封存。
- scripts/v4_s3e_score.py，传 T、D、预测目录和新目录，重建输入和实体顺序，输出读出及原题配对指标。
- scripts/v4_s3e_balance.py，传 T、预测目录和新 JSON，检查换色后的文本、图像张量及事后双次读出。
- scripts/v4_s3e_browser.py，传 T、预测目录和新 HTML，生成 991 组仅含符号画布与模型分数的离线页。
- scripts/v4_s3e_record.py，传 T、权重及新目录，调用 S3b 单卡预测并在计时后存档最后一张画布，输出单独摘要。
- scripts/v4_s3e_gpu.sh，传 T、权重、依赖归档及新目录，在 gpuq 单卡工作区调用带存档的 SymPL。
- scripts/v4_s3e_gpu_score.py，传 demo、sympl 或 visual 和相应运行目录及输出 JSON，复核最后调用、输入图像或视觉对照逐题分数。
- tests/test_v4_s3e.py，unittest 发现，构造颜色、错配、翻转、歧义、对照与归档测试。
- reports/v4_s3e_readout/protocol.md，运行前固定像素诊断和 CLIP 变换、评分规则，供读出脚本核对。
- reports/v4_s3e_readout/README.md，当前结论、限制、复现入口。results 由 score 和 balance 生成，demo.json 由 gpu_score 核验历史示例，两个 jsonl.gz 来自 E/main 原始记录的无损压缩。NAS 的 E/readout.html 由 browser 生成，日志、预测和封存路径在进度中。

## SpatialFrame v4 S3d · 全量几何对照和空间模型适配

以下为当前开发入口。用法和运行目录见[复现说明](../reports/v4_s3d_fullscope/README.md)，T 为 S3a 范围，D 为本次运行，W 为 SymPL 权重。封存后再离线计分。

- src/mirrorframe/scene_queries_v4.py，由检测及轮换核查调用，从题干及无序词表提取关系和参与实体。
- src/mirrorframe/entity_binding_v4.py，由朝向估计和场景回放调用，从候选框给出独立或联合分配与所需裁剪。
- src/mirrorframe/scene_geometry_v4.py，由场景回放调用，依据框、深度图和朝向计算位置和六种几何答案。
- src/mirrorframe/body_geometry_v4.py，由姿态、局部图像排序与核查调用，将文本、关键点与相似度转为身体侧别或屏幕侧别。
- scripts/v4_s3d_detect.py，传 T 和新目录，按图像与实体表输出 Grounding DINO 检测分片和题目映射。
- scripts/v4_s3d_depth.py，传 T 和新目录，可加 --fetch，输出 Depth Anything V2 相对逆深度图压缩包与批次记录。
- scripts/v4_s3d_heading.py，传 T、W、检测目录和新目录，输出 Orient Anything 角度与裁剪框。并发时 --pid 指向检测主进程。
- scripts/v4_s3d_verify.py，由回放及评分调用，核验协议、代码、输出摘要和逐题覆盖。
- scripts/v4_s3d_replay.py，传 T、D 和新目录，读取三种感知记录并输出场景、六种逐题决策和摘要。
- scripts/v4_s3d_circular.py，传 T 和新目录，核对两个官方 TSV 的题干、图片与轮换顺序，输出无答案排列及核查记录。
- scripts/v4_s3d_scene_score.py，传 T、D 和新目录，重算逐题决策，核验轮换答案与翻转配对，输出分组成绩和审计。
- scripts/v4_s3d_attribution.py，传 T、D 和新 JSON，拆分实体绑定、覆盖率和共同作答的净效应。
- scripts/v4_s3d_depth_check.py，传 T、D 和新 JSON，在深度中位数为零的同一批题上比较两种事后回退。
- scripts/v4_s3d_canvas.py，传 T、D、W 和新目录，用相同的场景渲染 SymPL 画布，保存语义读出与 PNG。
- scripts/v4_s3d_canvas_score.py，传 T、D、W、画布目录和新 JSON，逐图重绘核验并分离朝向与绘图的差异。
- scripts/v4_s3d_pose.py，传 T 和新目录，输出原图及镜像的 RTMW 或 AP-10K 关键点及候选。
- scripts/v4_s3d_patch_assets.py，传输出 JSON，可加 --fetch，核验或下载固定的 CLIP 权重与处理器。
- scripts/v4_s3d_patch.py，传 T、姿态目录和新目录，用局部图像和问题生成相似度与五种答案。
- scripts/v4_s3d_body_score.py，传 T、D 和新目录，复核姿态排序和题目映射，输出 MirrorQA 汇总和镜像诊断。
- scripts/v4_s3d_identity.py，传 T、D 和新 JSON，事后比较反转屏幕左右和四选一错误成分。
- scripts/v4_s3d_specialist.py，prepare 传 T、轮换目录、作者源码压缩包、新目录以固定直答任务，verify 传模型目录与新 JSON 核对权重和张量索引。
- scripts/v4_s3d_processor.py，传模型、源码包、范围、计划目录及新 JSON，检查选项回映和每个集合的真实输入张量。
- scripts/v4_s3d_direct.py，传模型目录、源码包、新目录，demo 加 W 或 benchmark 加 T、计划目录和数据集，生成 SpatialReasoner 回答及运行封存。
- scripts/v4_s3d_direct_score.py，传 T、计划目录、完整模型运行及新目录，核对顺序与来源，输出原序和轮换一致性成绩。
- scripts/v4_s3d_gpu.sh，gpuq 工作区入口，传模式、范围、权重、环境归档及摘要、输出目录等，在单卡运行 SymPL、视觉提示或直答。
- tests/test_v4_s3d.py，unittest 发现，以构造样本验证角色、几何、反射、回答还原、覆盖和封存失败。
- reports/v4_s3d_fullscope/README.md，当前开发结果、来源和复现命令。其下 body、scene 为评分及归因脚本生成的汇总，specialist_files.json 为固定模型仓库清单，processor.json 为六组真实输入核查，demo.json 汇总 sr-demo 和 sr-demo-full 的封存摘要、耗时及严格解析结果。计划、日志和感知记录位于 artifacts/runs/*_v4_s3d_fullscope，具体运行及摘要见进度。

## SpatialFrame v4 S3c · 几何工具对照

- src/mirrorframe/plane_tools_v4.py，供合成场景入口调用，输入 RGB 和显式视角题，输出目标及观察者位置、工具选择与六组几何判定。
- src/mirrorframe/metric_tools_v4.py，供自然图像入口调用，输入题干、无序选项、像素或感知观测，返回语义答案、简化对照与失败原因。
- scripts/v4_s3c_run.py，传 S3A_RUN MODEL_ROOT NEW_OUTPUT，处理 COMFORT 的 3,600 张图像，写入观测、预测、批次时间和封存。
- scripts/v4_s3c_natural.py，传 S3A_RUN NEW_OUTPUT，核验 v3 感知缓存，写出 CV-Bench 与 BLINK 全部分题预测和封存。
- scripts/v4_s3c_score.py，传 S3A_RUN S3C_RUN NEW_OUTPUT，核验来源与观测重放，离线计算准确率、配对差、视角切换和耗时。
- scripts/v4_s3c_parallax.py，传 predict S3A_RUN NEW_OUTPUT 或 score S3A_RUN OUTPUT S3C_RUN，追加 BLINK 双向视差诊断，输出独立封存与 parallax.json。
- tests/test_v4_s3c.py，由 unittest 发现，使用合成框与像素校验视角变换、退化处理、缓存筛选、配对及封存。
- reports/v4_s3c_geometry/README.md，记录当前结论、比较边界与重跑命令。目录中的 comfort.json、natural.json、timings.json 和 audit.json 由评分脚本生成，最后一项包含输入和汇总的 SHA-256。parallax.json 由追加诊断脚本生成，独立摘要见 progress.md。逐题文件和日志存于 artifacts/runs/*_v4_s3c_comfort/，见 progress.md。

## SpatialFrame v4 S3b · 当前 SymPL 端到端适配

- scripts/v4_s3b_requirements.txt，供隔离目录的 pip --no-deps --target 安装，固定叠加在 spatialframe 环境上的库版本。
- scripts/v4_s3b_prepare.py，传 ROOT 校验 BERT 配置与词表，可用 --fetch 补齐，输出文件摘要。
- scripts/v4_s3b_runtime.py，供运行脚本从上游归档和已核验的本地权重构造原控制器和视觉模块，含检测源码兼容修复。
- scripts/v4_s3b_run.py，传 demo ROOT OUT 或 benchmark ROOT OUT --scope S3A_RUN，运行单例或单卡正式预测，输出无标签逐题调用与封存。
- scripts/v4_s3b_score.py，传 S3A_RUN BENCHMARK_OUTPUT，离线核验并汇总基准结果和共享场景的解析对照，仅接收完整单卡输出。
- scripts/v4_s3b_verify.py，传 inputs 或 demo、ROOT、输入目录及输出文件，核验实际图像、题干映射或示例调用和画布。
- tests/test_v4_s3b.py，unittest 发现，检查示例、上游兼容修复、类别映射、解析方向、输入约束及失败分母。
- reports/v4_s3b_runtime/README.md，当前边界、单例证据和复核命令。目录中的 demo.json、inputs.json 和 layout.png 来自上述运行及验证脚本，dependencies.json 汇总本次实测库版本及 BERT 摘要。原始日志位于 artifacts/runs/*_v4_s3b_sympl/，见 progress.md。

## SpatialFrame v4 S3a · 固定感知与复现准备

- scripts/v4_s3_population.py，传 RUN，读 v3 封存清单及排重表，分开输出问题、图像索引、SymPL 改写和评分标签。
- scripts/v4_s3_assets.py，传 ASSET_ROOT OUTPUT_JSON，校验外部源码和权重，--fetch 补齐缺失项，输出摘要。
- scripts/v4_s3_layout.py，供重放和诊断调用，读取固定上游 Python 函数与几何观测，输出画布、确定性读出及解析结果。
- scripts/v4_s3_replay.py，传 RUN ASSET_ROOT，从 v3 已核验观测生成 layout 图包与逐题记录。
- scripts/v4_s3_reproject.py，传 RUN ASSET_ROOT，固定候选框，用作者取点函数及原深度重新生成 reproject 记录和图包。
- scripts/v4_s3_score.py，传 RUN，复核两组渲染和原题映射，离线评分并输出 audit.json。
- scripts/v4_s3_binding.py，传 RUN ASSET_ROOT，复算交换顺序和替换重叠框，保存选择记录及 binding.json。
- scripts/v4_s3_visual.py，prepare RUN ASSET_ROOT 生成 visual_v2 四条件输入，infer RUN ASSET_ROOT NEW_OUTPUT 供 gpuq 单卡运行，输出原始回答及模型耗时。
- scripts/v4_s3_visual_score.py，传 RUN REPLIES_DIR，复核完整性、解析四条件回答并输出 visual_metrics.json，待推理。
- tests/test_v4_s3.py，unittest 发现，验证范围、方向、候选冲突、绘图编号和分母；有外部缓存时实测作者内核。
- reports/v4_s3_sympl/README.md，当前诊断、限制、复核命令。目录下生成的 JSON 来自上述冻结、资产、评分、绑定及视觉准备脚本。实际观测和图像在 artifacts/runs/*_v4_s3_sympl/，位置见 progress.md。外部资产在 /root/nas/model/sympl_v1，仅摘要随 Git。

## SpatialFrame v4 S2 · 多假设与视觉验证

- src/mirrorframe/verification_v4.py，供 S2 重放调用，根据检测框、三维方位和查询轴构造有限状态、计算答案条件信息量及探测后验。
- scripts/v4_s2_extract.py，传 RUN，从只读 v3 观测和 S0 范围复核 915 个问题，生成不含答案的 queries.json。
- scripts/v4_s2_views.py，传 RUN 和工作数，读取问题、公开图像和首选框，新测双短语定位与镜像方向，输出 views.jsonl 和摘要。
- scripts/v4_s2_replay.py，传 RUN，按边际、信息增益、随机或固定策略分配开销，输出用量表、条件决策与 3DSR 逐题答案。
- scripts/v4_s2_probes.py，传 AV2_RUN RUN，使用标记图和开发集原始观测，采集局部检测及镜像朝向反事实，输出 probes 与摘要。
- scripts/v4_s2_av.py，传 AV2_RUN RUN，限制单题取用的观测，重算解析几何，输出 AV2 调度和逐题结果。
- scripts/v4_s2_report.py，传 AV2_RUN RUN NEW_REPORT，核对记录、连接开发标签、统计配对区间和旧模型对照，生成紧凑报告。
- scripts/v4_s2_ceiling.py，主报告后传 RUN REPORT，读取已评分的预测和标签，计算来源组全对率、单次与双次验证的事后覆盖上界，生成 ceiling.json。
- tests/test_v4_s2.py，unittest 检查答案极性、信息量、调度预算、镜像恢复、局部框坐标以及组内配对。
- [reports/v4_s2_verification/README.md](../reports/v4_s2_verification/README.md)，方法、结果解读与命令。design.md 记录分阶段设定的比较范围，av2、3dsr、audit JSON 为报告脚本生成的汇总和核验索引。逐题观测、调度和测试日志在 artifacts/runs/*_v4_s2/，按 audit.json 查找。

## SpatialFrame v4 S1 · 三车视角试验

- scripts/v4_av2_sources.py，传 CACHE RUN，读取 Argoverse 2 公开训练与验证日志，输出种子队列、元数据压缩包和逐段校验摘要。
- scripts/v4_av2_project.py，传 CACHE RUN，以多相机标定和三维框筛查单日志三车视图，写 scan.jsonl。
- scripts/v4_av2_frames.py，传 CACHE RUN COCO_RUN，对齐照片、车辆时刻、地图位置和历史指纹，输出 frames 与初筛 pool。最终划分以 packet 为准。
- scripts/v4_av2_packet.py，传 CACHE RUN，按城市冻结成员、画环、生成对照题、私有预标和人审抽题清单。
- src/mirrorframe/av2_input_v4.py，供开发脚本调用，从单题、选项和 RGB 解析标记与观察角色，分配检测框和计算五种几何答案。
- scripts/v4_av2_dev.py，传 RUN，仅读开发公开问题与标记图，执行 CPU Grounding DINO 和 Orient Anything，封存观测和逐题预测。
- scripts/v4_av2_review.py，传 RUN SPLIT NEW_OUTPUT 和可选真人答卷，生成离线页面、已查与扩审清单。
- scripts/v4_av2_sites.py，传 CACHE RUN，回查轨迹、标记对象和时间段，生成 site_clusters.json 空间及时间分组。
- scripts/v4_av2_verify.py，传 CACHE RUN COCO_RUN NEW_REPORT，核验隔离与开发预测，输出配对指标、分组区间和特权信息诊断。
- tests/test_v4_av2.py，unittest 合成输入覆盖投影、时序、主体变更、朝向、框分配、配对评分与空间聚类。
- [reports/v4_av2_pilot/README.md](../reports/v4_av2_pilot/README.md)，开发试验、判断与复现入口。pilot-protocol.md 记录开发推理前的比较协议，供核验及重建。该目录内 manifest、audit、predictions、dev JSON 由上述脚本产生。逐题数据、观测、抽检页和日志在 artifacts/runs/*_v4_s1_av2/，标定和照片按日志编号缓存于 /root/nas/datasets/spatialframe_v4/av2_sensor_v1，留 NAS。

## SpatialFrame v4 S1 · 受控语言试验

- src/mirrorframe/spatial_input_v4.py，供开发推理调用，输入 RGB、问题、选项和姿态观测函数，输出三种参考系规则的答案或弃答。
- scripts/v4_s1_history.py，从旧图清单、原始档案和公开图片生成已知 COCO 编号、历史照片及镜像指纹索引。
- scripts/v4_s1_sources.py，传缓存和运行目录，按关键点标注冻结下载顺序，生成图片缓存和校验清单。
- scripts/v4_s1_packet.py，传运行目录，筛查来源和重复图，生成原始划分、公开题目、私有预标及分组抽检表。
- scripts/v4_s1_dev.py，传缓存和运行目录，CPU RTMW 仅推理开发集，保存预测后评分和计算配对样本量。
- scripts/v4_s1_review.py，传缓存、批次目录、划分和新输出目录，可按轮次追加人工答卷，输出盲审页面、抽检和扩审状态。
- scripts/v4_s1_verify.py，传缓存、运行根和新报告目录，核验公开题、来源和开发指标，输出审计及来源隔离表。
- scripts/v4_s1_supplement.py，传运行根、报告目录和新批次目录，按隔离表顺序加入候补，产生补充批次及严格成员表。
- scripts/v4_s1_redraw.py，传运行根、报告目录和新批次目录，从被隔离抽检题所在组的剩余题目中重抽，生成独立补抽清单。
- tests/test_v4_s1.py，unittest 合成测试输入边界、配对计分、筛查、尾组补抽、候补和审核升级，测试答卷不进入数据。
- [reports/v4_s1_pilot/README.md](../reports/v4_s1_pilot/README.md)，中文试验决策与复现指南。同目录 manifest、audit、pilot、quarantine、supplement 和 redraw JSON 由上述脚本生成。artifacts/runs/*_v4_s1/ 收录对应原始清单、预测、离线审核页、日志和补充批次，原图及标注源缓存位于 /root/nas/datasets/spatialframe_v4/coco2017_v1，均留 NAS。

## SpatialFrame v4 S0 · 前序诊断

- scripts/v4_s0_replay.py，CPU 回放冻结专家、解除指定回退、重训路由对照，传入新目录生成预测数组和分组分数。
- scripts/v4_s0_geometry.py，传入新目录，从冻结检测框构造候选，生成实体投影、朝向及解析器诊断记录。
- scripts/v4_s0_verify.py，传入运行根和新报告目录，逐题复核、计算来源组区间并导出汇总与证据索引。
- tests/test_v4_s0.py，unittest 覆盖约束范围、选项对齐、候选身份、投影方向、加权 AUROC。
- [reports/v4_s0_diagnostics/README.md](../reports/v4_s0_diagnostics/README.md)，中文决策与复现。该目录的模型 JSON、geometry.json、audit.json 为上述脚本生成的紧凑报告。artifacts/runs/*_v4_s0/ 为同一组脚本生成的逐题记录和测试日志，按 audit.json 寻址。
- 上述入口使用 v3 只读封存。docs/progress.md 为交接，docs/implementation_plan.md 记录 v4 后续顺序。

## SymGuard S6a/S6b · 已定稿交付

- [README.md](../paper/acl_symguard_v3/README.md)（active）构建、阅读与跨存储复现入口，说明所需的 NAS 源工件和 CPU / TeX 命令。
- [main.tex](../paper/acl_symguard_v3/main.tex)（active）匿名双栏入口，从节文件、宏、图表与参考文献编译英文 PDF。
- [main.pdf](../paper/acl_symguard_v3/main.pdf)（generated）匿名排印交付件，由隔离编译与布局核验产生，已完成 S6b 逐页审阅与题注复核。
- [manuscript_zh.md.in](../paper/acl_symguard_v3/manuscript_zh.md.in)（active）与各英文章节对应的中文源模板，引用数值与全部表格占位符。
- [manuscript_zh.md](../paper/acl_symguard_v3/manuscript_zh.md)（generated）数值绑定后的可读中文全文，包括全部表格及四图链接。
- [custom.bib](../paper/acl_symguard_v3/custom.bib)（active）由出版方与 arXiv 元数据合并的 BibTeX 库，供主稿引用。
- [bib_audit.json](../paper/acl_symguard_v3/bib_audit.json)（active）逐条索引题名、作者、来源 URL、年份及审核状态，对照 custom.bib。
- [acl.sty](../paper/acl_symguard_v3/acl.sty)（active）匿名审稿官方 ACL 样式，生成器与前作做字节比对。
- [acl_natbib.bst](../paper/acl_symguard_v3/acl_natbib.bst)（active）官方 ACL 参考文献排版，供 BibTeX 使用。
- [numbers.tex](../paper/acl_symguard_v3/numbers.tex)（generated）从 S0–S5 的密封结果绑定正文宏。由 build_symguard_paper.py 重建。
- [paper_audit.json](../paper/acl_symguard_v3/paper_audit.json)（generated）源封存、重建摘要、页边界、双语工件、PDF 核验回执与绑定 PDF 摘要的终审记录。
- [unittest.log](../paper/acl_symguard_v3/unittest.log)（generated）完整 unittest discovery 的交付日志。
- [scripts/build_symguard_paper.py](../paper/acl_symguard_v3/scripts/build_symguard_paper.py)（active）读取冻结 JSON 与逐题矩阵，产生全部表格、宏和双语对应数值。
- [scripts/render_figures.py](../paper/acl_symguard_v3/scripts/render_figures.py)（active）读取哈希绑定的原图、画布、三维缓存和真实策略，输出四张 PDF 与 300 DPI PNG。
- [scripts/verify_symguard_paper.py](../paper/acl_symguard_v3/scripts/verify_symguard_paper.py)（active）从固定提交与阶段封存独立核验输入、表值、重建字节、文献与 PDF，成功后发布审计。
- [sections/01_intro.tex](../paper/acl_symguard_v3/sections/01_intro.tex)（active）双案例动机与贡献，供 main.tex 编译。
- [sections/02_related_work.tex](../paper/acl_symguard_v3/sections/02_related_work.tex)（active）按参考系、布局提示与工具学习定位前作，供主稿引用。
- [sections/03_grammar_perception.tex](../paper/acl_symguard_v3/sections/03_grammar_perception.tex)（active）参考系语法、信噪阻尼与误差传播推导。
- [sections/04_symguard_rl.tex](../paper/acl_symguard_v3/sections/04_symguard_rl.tex)（active）折外估计、训练目标、共识掩码与恒等早退证明。
- [sections/05_setup.tex](../paper/acl_symguard_v3/sections/05_setup.tex)（active）密封分母、P5 别名口径、抽样与分阶段计时协议。
- [sections/06_results.tex](../paper/acl_symguard_v3/sections/06_results.tex)（active）正负结果、分参考系比较、干预与物理开销分析。
- [sections/07_conclusion.tex](../paper/acl_symguard_v3/sections/07_conclusion.tex)（active）主文结论及页界标签。
- [sections/08_limitations_ethics.tex](../paper/acl_symguard_v3/sections/08_limitations_ethics.tex)（active）独立验证局限、伦理及机器标签来源。
- [sections/99_appendix.tex](../paper/acl_symguard_v3/sections/99_appendix.tex)（active）发布类别、折外故障切片、反向路径与设备时钟附表。
- [figures/](../paper/acl_symguard_v3/figures/)（generated）四张可缩放 PDF 与检查用 PNG，全部由 render_figures.py 生成，摘要见 paper_audit.json。
- [tables/](../paper/acl_symguard_v3/tables/)（generated）Tables 1–6、联合表面板及附录，全由 build_symguard_paper.py 从封存证据生成，摘要见 paper_audit.json。
- [test_v3_acl_paper.py](../tests/test_v3_acl_paper.py)（active）对篡改表值、硬编码、失效引用、匿名设置及 Page 8/9 边界做负向回归。

## SymGuard S5

- [延迟采样与分阶段五臂控制器](../scripts/v3_s5_latency_probe.py)（active）以 `prepare RUN` 从 S1 冻结 ID 和公开 RGB 生成两份有序清单，以 `measure RUN` 调用单卡运行时。
- [单卡运行时](../scripts/v3_s5_runtime.py)（active）供 measure 调用，从本地权重和 CUDA 设备生成容量回执；在同一卡上按 A、B1、B2、C、D 独立加载与释放冻结模型，记录每段物理显存。
- [逐试验复算](../scripts/v3_s5_recount.py)（active）以 RUN 为参数，从完整 NAS trials.jsonl 校验 600 次时钟和动作，输出盲封存、按来源组配对的加速比区间及封存后对账。
- [离线单测](../tests/test_v3_s5_latency.py)（active）用 CPU 合成时钟和模型回调验证短路、数据隔离、相加、分位数与组配对统计。
- [S5 实测报告](../reports/v3_s5_latency/README.md)（active）提供 Table 6、Pareto、五臂对账、硬件与复现命令。目录内 sample.json 和 capacity.json 为冻结样本与旧预检；unittest.log 为全量测试输出。
- [原始轨迹与设备证据](../reports/v3_s5_latency/trials.jsonl)（generated）由 gpuq measure 从公开 RGB 与冻结权重产生。同行目录 smoke.json、protocol.json、device.json 记录冒烟、阶段顺序和峰值。NAS RUN 的 memory_*.csv 为各次加载期间的物理显存采样。
- [盲封存及复算](../reports/v3_s5_latency/seal.json)（generated）由 recount 校验原始试验后产生；同目录 latency_metrics.json 与 independent_recount.json 提供延迟分解、加速比区间、Pareto 与封存后预测核对。

## SymGuard S4

- [终评入口](../scripts/v3_s4_evaluate.py)（active）用 `--prepare` 校验盲链并重放原始朝向，`--score` 在 S0 标签与 S3 预测上计分，`--supplement` 复算角度、极性及故障区间。
- [独立标量复核](../scripts/v3_s4_recount.py)（active）从 S0 原 ID 与 S1–S3 专家、策略矩阵重建分母、种子准确率与代表性区间，`--seal` 绑定当前交付文件。
- [离线测试](../tests/test_v3_s4_benchmark_eval.py)（active）使用合成输入检查封存、翻转对、轨迹、别名、聚类与误差桶。
- [S4 实测报告](../reports/v3_s4_benchmark_eval/README.md)（active）列出 Tables 1–5、Figure 4a/b 数字及适用边界。目录内生成的 metrics、supplement、真实案例、独立复算、全量测试日志与交付摘要由上述两个入口及 unittest 产生。
- `artifacts/runs/v3_s4_20261217T092526Z_pengxingchen-91/`（generated，NAS）保存分母索引、公开原始朝向重放及先验校验。正式文件摘要见[封存](../reports/v3_s4_benchmark_eval/seal.json)，早期定性索引及中间复核留在原目录。

## SymGuard S3

- [盲前向采集](../scripts/v3_s3_gpu_prep.py) 读取 S1 公开观测与 S2 发布清单，prepare 生成分层故障画布，forward 在 gpuq 单卡采集循环矩阵。生成物保存在 artifacts/runs/v3_s3_* 的 blind 与 canvas 目录。

- [策略实现](../src/mirrorframe/symguard_rl_v3.py) 供 CPU 训练及延迟调用入口使用，输入原图循环概率和分层观测，输出合法答案、动作、早退和成本。
- [训练与封存](../scripts/v3_s3_symguard_rl.py) 从冻结 S1/S2/S3 矩阵生成二维观测、嵌套 OOF 工作点、策略权重及盲预测。
- [独立复算](../scripts/v3_s3_recount.py) 验证完整封存后，用原始专家矩阵与策略权重逐题执行并对照训练和 MirrorQA dev 标量与聚类区间。
- [离线单测](../tests/test_v3_s3_symguard_rl.py) 用合成观测检验几何、置换、掩码定理、配对优化和开封门禁。
- [S3 报告目录](../reports/v3_s3_symguard_rl/README.md) 维护复现命令及冻结协议，生成报告按目录归档。包含 seal.json、metrics.json、routing.json、independent_recount.json 与 unittest.log。全量模型矩阵与策略权重由训练脚本写入 NAS 运行目录，目录及校验摘要见[阶段交接](progress.md)。

## SymGuard S0

| 路径 | 状态、调用及输入输出 |
|---|---|
| [设计总案](plan/symguard_unified_perspective_reasoning_v3.md) | 现行。主仓原案的逐字节快照，指导 S0–S6。 |
| [.gitattributes](../.gitattributes) | 现行。对设计原件保留 Markdown 双空格硬换行。 |
| [下载器](../scripts/v3_s0_fetch.py) | 现行。给定 Hub 修订及仓名，断点下载、验证公开对象哈希并写 NAS 快照回执。 |
| [标准化入口](../scripts/v3_s0_setup.py) | 现行。按基准读取发布数据及 R0，写 NAS 版本目录的图像、公开行及金标行。 |
| [独立复算](../scripts/v3_s0_recount.py) | 现行。校验选项与字段，解码主图和附图，比对原始分母，生成 NAS 原图审计 original_3dsr_images.jsonl、训练重叠及整组排除 ID。 |
| [深度估计](../src/mirrorframe/depth_3d_local.py) | 现行。供 S0 冒烟和后续工具调用，RGB 与 xyxy 像素框输入，输出公制深度、焦距、质心及三轴散布。 |
| [朝向估计](../src/mirrorframe/orient_3d_local.py) | 现行。裁剪图输出 360 概率、角统计量及置信度。S1 传入框深度 IQR，阻尼肩髋深度差，并利用解剖横向排序校正清晰主体的正背极性。 |
| [冒烟脚本](../scripts/v3_s0_smoke.py) | 现行。读取冻结训练图及对应工具观察，运行两模型并写实测 JSON。 |
| [S0 测试](../tests/test_v3_s0_readiness.py) | 现行。离线输入核验点投影、角跨零、姿态退化、像素编码和清单字段。 |
| [S0 回执目录](../reports/v3_s0_readiness/README.md) | 生成及维护。包含协议、613 项单测日志、真实单卡冒烟、独立复算、九套来源的就绪回执及 seal.json；完整资产存储在协议所列 NAS。 |

## FrameGuard v2 · ACL 匿名审阅稿

下列源文件为现行论文工程。构建与视觉交接位置见 [进度](progress.md)。

- [README.md](../paper/acl_frameguard_v2/README.md)。现行终稿阅读与复建入口，说明归档内容及历史指标依赖。
- [main.tex](../paper/acl_frameguard_v2/main.tex)。匿名双栏入口，输入章节、标量与图表，经 pdfLaTeX / BibTeX 编译成 main.pdf。
- [acl.sty](../paper/acl_frameguard_v2/acl.sty)。ACL 官方评审样式，由 main.tex 加载，生成匿名标题、双栏及行号。
- [acl_natbib.bst](../paper/acl_frameguard_v2/acl_natbib.bst)。ACL 官方 BibTeX 样式，从引用和文献库排印参考文献。
- [custom.bib](../paper/acl_frameguard_v2/custom.bib)。经核对的 27 条文献，供 BibTeX 编译。
- [bib_audit.json](../paper/acl_frameguard_v2/bib_audit.json)。逐条保存作者、题目、年份和原始来源，与文献库核对。
- [scripts/build_acl_tables_and_figs.py](../paper/acl_frameguard_v2/scripts/build_acl_tables_and_figs.py)。使用 spatialframe Python 运行，从 R0–R6 封存 JSON 和两份经哈希核对的历史 RL 指标 生成标量、booktabs 表及矢量 PDF。
- [scripts/verify_acl_paper.py](../paper/acl_frameguard_v2/scripts/verify_acl_paper.py)。使用同一环境运行，临时重建、逐值核对、编译、检查匿名与物理页码，发布 PDF 和审计回执。
- [manuscript_zh.md](../paper/acl_frameguard_v2/manuscript_zh.md)。逐节中文对照，含方法、指标、负结果、局限与附录。
- [sections/01_intro.tex](../paper/acl_frameguard_v2/sections/01_intro.tex)。英文 Introduction 章节，由 main.tex 纳入匿名正文或附录。
- [sections/02_related_work.tex](../paper/acl_frameguard_v2/sections/02_related_work.tex)。英文 Related Work 章节，由 main.tex 纳入匿名正文或附录。
- [sections/03_problem_diagnosis.tex](../paper/acl_frameguard_v2/sections/03_problem_diagnosis.tex)。英文 Problem and Diagnosis 章节，由 main.tex 纳入匿名正文或附录。
- [sections/04_method.tex](../paper/acl_frameguard_v2/sections/04_method.tex)。英文 Method 章节，由 main.tex 纳入匿名正文或附录。
- [sections/05_setup.tex](../paper/acl_frameguard_v2/sections/05_setup.tex)。英文 Experimental Setup 章节，由 main.tex 纳入匿名正文或附录。
- [sections/06_results.tex](../paper/acl_frameguard_v2/sections/06_results.tex)。英文 Results 章节，由 main.tex 纳入匿名正文或附录。
- [sections/07_conclusion.tex](../paper/acl_frameguard_v2/sections/07_conclusion.tex)。英文 Conclusion 章节，由 main.tex 纳入匿名正文或附录。
- [sections/08_limitations_ethics.tex](../paper/acl_frameguard_v2/sections/08_limitations_ethics.tex)。英文 Limitations}\label{sec:limitations 章节，由 main.tex 纳入匿名正文或附录。
- [sections/99_appendix.tex](../paper/acl_frameguard_v2/sections/99_appendix.tex)。英文 Prompt interfaces 章节，由 main.tex 纳入匿名正文或附录。
- [核验回归测试](../tests/test_v2_acl_paper.py)。unittest 在临时副本检测区间、逐种子和调用率篡改，以及正文未绑定数值。
- 生成物 [numbers.tex](../paper/acl_frameguard_v2/numbers.tex)、[tables/](../paper/acl_frameguard_v2/tables/)、[figures/](../paper/acl_frameguard_v2/figures/) 由同一构建器生成，文件摘要逐件保存在 [paper_audit.json](../paper/acl_frameguard_v2/paper_audit.json)。[main.pdf](../paper/acl_frameguard_v2/main.pdf) 为视觉复核用匿名编译稿。

## FrameGuard v2 · R6 单卡延迟与终版图表

- [延迟探针](../scripts/v2_r6_latency_probe.py) 为现行入口。`prepare RUN` 从冻结公开 dev 清单分层抽样，`measure RUN` 对每一策略和种子独立执行 4B 原图、观察栈、4B 后处理三个常驻阶段，装载期间遇外部进程则在同卡等待，生成含分项时间的逐题回执、封存及 latency_metrics.json。
- [终版资产生成器](../scripts/v2_r6_build_paper_bundle.py) 接收延迟 RUN，从阶段指标、复核回执和封存生成六组三格式表、两张 300 DPI 图及总述，目标为 reports/v2_paper_final_bundle/。
- [终版校验器](../scripts/v2_r6_verify_bundle.py) 接收同一 RUN，检查源封存、逐题延迟、三格式数值及文件清单，输出 bundle_audit.json。
- [CPU 夹具](../tests/test_v2_r6_bundle.py) 通过 unittest 在临时目录生成合成指标与回执，检查缺件、完整出包、逐格式篡改和原始回执哈希。
- [公开抽样清单](../reports/v2_r6_latency/sample.json) 为探针 prepare 的生成物，含 100 个有序 dev ID、分层配额、种子及哈希。NAS 对应运行目录与后续实测命令见[进度](progress.md)。

- [R6 实测报告](../reports/v2_r6_latency/README.md) 为正式 1,200 条试验的中文汇总。目录内 sample.json、protocol.json、latency_metrics.json、blind_seal.json、seal.json 为探针生成的紧凑副本，绑定 NAS 逐题记录、设备和四策略指标。
- [论文终版图表包](../reports/v2_paper_final_bundle/README.md) 为已验收生成物。Table1–Table6 各含 Markdown、LaTeX 和 CSV，Figure1 与 Figure2 为 300 DPI PNG。seal.json 绑定生成文件和阶段来源；bundle_audit.json 核对每个格式的数值；unittest.log 保存主控全量测试结果。
- `artifacts/runs/v2_r6_*/` 保存每次 prepare 的抽样、正式运行的原始 trials.jsonl 和封存。失败尝试单独保留。成功目录内 queue_bundle/ 保存 GPU 作业验收的渲染版本；发布版本的数值和图像像素逐项核对。运行 ID、哈希与再验证命令见[进度](progress.md)。

## FrameGuard v2 · R5 独立盲测

- [v2_r5_collect_and_forward.py](../scripts/v2_r5_collect_and_forward.py) 是现行入口。prepare 从公开草稿、覆盖 ID、历史回执生成无答案清单，forward 生产本地观察和物理循环 logits，seal 复放冻结策略并绑定盲文件，dispatch 提交限时排队的单卡作业。
- [v2_r5_evaluate.py](../scripts/v2_r5_evaluate.py) 接收 RUN，核验完整盲封存后打开两套机器标签，输出分组命中、调用、配对翻转和来源簇区间。
- [v2_r5_recount.py](../scripts/v2_r5_recount.py) 接收 RUN，从原始标签和封存向量独立重建成员、标量命中及区间，核对 metrics 并生成三张核心对照表、配对区间解读和复算回执。
- [test_v2_r5_blind_eval.py](../tests/test_v2_r5_blind_eval.py) 是 unittest 的合成盲测夹具，核对公开输入白名单、门禁、冻结 R4 权重守门、成对准确率及复算。
- [R5 交接](../reports/v2_r5_blind_consensus/README.md) 为生成的终评，收录三个分母、命中及配对差异。相邻 metrics.json、seal.json 和 independent_recount.json 分别为逐项统计、盲预测封存和独立复核回执。[协议](../reports/v2_r5_blind_consensus/protocol.json) 绑定输入、上游与程序，[就绪回执](../reports/v2_r5_blind_consensus/readiness.json) 记录逐卡状态和清单哈希，[全量单测日志](../reports/v2_r5_blind_consensus/unittest.log) 为生成输出。
- `artifacts/runs/v2_r5_*/` 存放 prepare 生成的公开清单，后续 forward 与 seal 输出按运行目录保存。正式运行身份见就绪回执。

## FrameGuard v2 · R4 冻结专家 CPU 仲裁

- [v2_r4_train_and_eval.py](../scripts/v2_r4_train_and_eval.py) 为现行 CPU 入口。`prepare RUN` 从认证公开输入重建训练几何及双视图分数，`blind RUN` 用训练标签和 R0 五折训练两臂、选择阈值并封存全部盲预测。
- [v2_r4_recount.py](../scripts/v2_r4_recount.py) 接收 RUN 与报告目录，先校验封存，再从官方答案独立核对两种循环读出、调用、成对纠错和来源区间。
- [test_v2_r4_frameguard_rl.py](../tests/test_v2_r4_frameguard_rl.py) 为 unittest 提供 CPU 合成矩阵、几何守门、反事实梯度目标和预算选择验证。
- [R4 中文报告](../reports/v2_r4_frameguard_rl/README.md) 为正式结果入口。[协议](../reports/v2_r4_frameguard_rl/protocol.json) 记录输入、目标和预算，[封存](../reports/v2_r4_frameguard_rl/seal.json) 绑定每份预测、权重和折外结果，[指标](../reports/v2_r4_frameguard_rl/metrics.json) 提供逐种子与合并的配对结果，[复算回执](../reports/v2_r4_frameguard_rl/independent_recount.json) 绑定复核证据，[全测日志](../reports/v2_r4_frameguard_rl/unittest.log) 记录实际发现测试结果。
- `artifacts/runs/v2_r4_*/` 为 NAS 生成目录。prepare.json 绑定训练缓存，protocol.json 记录配置，oof_* 保存各折保持预测与选点，*.pt 为冻结策略头，blind/ 保存完整三种子预测与 seal.json。

## FrameGuard v2 · R3 证据条件微调

- [v2_r3_build_data.py](../scripts/v2_r3_build_data.py) 从封存训练回执、图像和最终训练标签生成双轨公开特征及三份监督清单。参数为新建的运行目录。
- [v2_r3_train.py](../scripts/v2_r3_train.py) 读取训练清单和三份上游 LoRA，在单卡内执行冒烟、正式微调、重载与盲前向。
- [training_audit.json](../reports/v2_r3_evidence_sft/training_audit.json) 为生成回执，记录 smoke 与三种子的真实更新步数、参数变化、重载误差和权重指纹。
- [v2_r3_audit.py](../scripts/v2_r3_audit.py) 从标签、曝光清单、优化日志与 safetensors 独立核验训练回执。
- [v2_r3_forward_and_gate.py](../scripts/v2_r3_forward_and_gate.py) 生成双轨物理循环 logits，核验三划分行数及矩阵轴，并在封存后拟合五折门控、评分。
- [v2_r3_recount.py](../scripts/v2_r3_recount.py) 使用运行目录独立复算门控选择和逐条件整数转移。
- [test_v2_r3_evidence_sft.py](../tests/test_v2_r3_evidence_sft.py) 为 unittest 提供语义、错框、曝光、循环索引与门控的 CPU 测试。
- [R3 报告](../reports/v2_r3_evidence_sft/README.md) 记录执行状态与验收范围。[协议](../reports/v2_r3_evidence_sft/protocol.json) 冻结训练分布与评分规则，[全测日志](../reports/v2_r3_evidence_sft/unittest.log) 保存发现测试的结果。
- `artifacts/runs/v2_r3_*/` 为 NAS 生成目录。训练语料由 build_data 生成，权重与前向由 train 生成，分别见 corpus_seal、种子回执及成功运行的 blind/seal。

- R3 生成结果由 [seal.json](../reports/v2_r3_evidence_sft/seal.json) 绑定全划分前向，由 [metrics.json](../reports/v2_r3_evidence_sft/metrics.json) 提供配对指标，由 [independent_recount.json](../reports/v2_r3_evidence_sft/independent_recount.json) 记录独立核对。

## FrameGuard v2 · R2 本地工具栈

- [scripts/v2_r2_gpu_pipeline.py](../scripts/v2_r2_gpu_pipeline.py)：单卡入口。传入 RUN 后依次写两题探针、三划分观察、训练校准及双规模三种子盲前向；加 --smoke 仅执行探针。
- [reports/v2_r2_local_stack/protocol.json](../reports/v2_r2_local_stack/protocol.json)：现行协议，记录训练分母、回退、阈值网格和配对区间算法。
- [reports/v2_r2_local_stack/unittest.log](../reports/v2_r2_local_stack/unittest.log)：生成记录，保存当前 R2 修复的全套 unittest 输出。
- [scripts/v2_r2_download_animal_pose.py](../scripts/v2_r2_download_animal_pose.py)：下载官方动物姿态权重，验证固定大小和完整指纹，输出共享清单。
- [src/mirrorframe/animal_pose_local.py](../src/mirrorframe/animal_pose_local.py)：由采集器调用，输入主体框及权重，输出原图坐标热图峰及部位关联。
- [src/mirrorframe/local_selector_v2.py](../src/mirrorframe/local_selector_v2.py)：由采集器调用，输入 RGB 原图和匿名候选裁剪，输出单 token 二元分差。
- [scripts/v2_r2_collect.py](../scripts/v2_r2_collect.py)：RUN SPLIT 读取公开图片题面，输出实测候选、分数和计时。
- [scripts/v2_r2_calibrate.py](../scripts/v2_r2_calibrate.py)：RUN 读取训练观察与训练标签，输出分折及最终阈值。
- [scripts/v2_r2_forward.py](../scripts/v2_r2_forward.py)：RUN SIZE SEED SPLIT 读取候选、阈值和适配器，输出循环 logits 及盲预测。
- [scripts/v2_r2_evaluate.py](../scripts/v2_r2_evaluate.py)：seal 或 grade RUN，用于全分母封存和配对计分。
- [scripts/v2_r2_recount.py](../scripts/v2_r2_recount.py)：RUN 从封存和评分明细独立复算命中、转换及区间。
- [tests/test_v2_r2_local_stack.py](../tests/test_v2_r2_local_stack.py)：unittest 检验翻转、渲染、拒选和评分入口。
- [reports/v2_r2_local_stack/README.md](../reports/v2_r2_local_stack/README.md)：正式交付报告，汇总双规模三种子准确率、来源配对区间、耗时与历史暴露。
- [reports/v2_r2_local_stack/status.json](../reports/v2_r2_local_stack/status.json)：生成回执索引，含探针、权重和队列快照指纹。
- [metrics.json](../reports/v2_r2_local_stack/metrics.json)：生成的模型、种子和题型计分、耗时、净收益及区间。
- [independent_recount.json](../reports/v2_r2_local_stack/independent_recount.json)：独立重算命中与区间后生成的封存摘要。
- [seal.json](../reports/v2_r2_local_stack/seal.json)：正式评分前生成的三个划分、18 份盲前向及校准身份摘要。
- NAS 生成目录 `artifacts/runs/v2_r2_*/` 保存运行观察和探针，由采集器生成，见 status.json。

## FrameGuard v2 · R1

|路径|状态、用途与输入输出|
|---|---|
|[frame_geometry_v2.py](../src/mirrorframe/frame_geometry_v2.py)|现行库。盲评入口传入公开题面、选项或工具观测，获得参考系、原序选项、归一化边际与结构标志。|
|[v2_r1_evaluate.py](../scripts/v2_r1_evaluate.py)|现行 CPU 入口。默认重放并封存物理循环预测；grade RUN OUTPUT 核验固定封存与解析器，投影 R0 成员并计算各基准分数与配对区间。|
|[v2_r1_recount.py](../scripts/v2_r1_recount.py)|独立 CPU 复核。输入原始运行、评分文件和输出路径，独立重建分母、命中、转换和来源簇 CI，输出绑定评分文件 SHA-256 的回执。|
|[test_v2_r1_dual_frame.py](../tests/test_v2_r1_dual_frame.py)|现行 unittest。合成题面、几何、配对与来源簇验证解析隔离、物理边界、回退与两套统计实现。|
|[R1 报告](../reports/v2_r1_dual_frame/README.md)|现行正式交付。README 汇总 14 项基准；metrics 含逐种子结果、共识分母及缺失 ID，independent_recount 为独立回执，另附原协议、盲封存与两份全测日志。|
|artifacts/runs/v2_r1_*|NAS 生成，输入与复现命令见 R1 报告。geometry、blind 和 coverage 保存逐题回执指纹、全循环预测及缺失候选 ID。正式目录由 protocol.json 指定。|

## FrameGuard v2 · R0

|路径|状态、用途与输入输出|
|---|---|
|[v2 总计划](plan/frameguard_ag_agent_v2_plan.md)|现行，原文同步自规划工作区，定义 R0–R6 的任务和验收条件。|
|[v2_r0_setup.py](../scripts/v2_r0_setup.py)|现行 CPU 入口，从 NAS 封存清单、官方划分和两方回执生成五折索引、共识集、就绪记录及 SHA-256 封存。|
|[v2_r0_recount.py](../scripts/v2_r0_recount.py)|独立 CPU 核验，从逐题原始回执、官方划分与历史指纹重建并核对发布清单，输出 independent_recount.json。|
|[test_v2_r0_setup.py](../tests/test_v2_r0_setup.py)|现行专项测试，以合成分组和回执检验分层分折、四选语义、弃答与回执冲突。|
|[R0 报告与使用说明](../reports/v2_r0_readiness/README.md)|现行报告。目录内生成的 JSON、日志按目录归档；seal.json 绑定协议、就绪记录、五折及三个共识集，独立复算绑定 seal。|
|artifacts/runs/v2_r0_*|NAS 生成目录；由上述两个脚本写入，每次运行路径见 R0_readiness.json。上游私有回执和权重保留在其原位置。|

[两步 GRPO 交付](../reports/interactive_grpo_v2/README.md)是本轮结果入口。目录内的逐题表、调用切换、训练曲线和资源清单来自同一次封存的三种子评测；完整权重、训练轨迹、恢复和成本记录位于清单指定的 NAS 路径。

[GRPO 采样复算](../scripts/verify_interactive_grpo_sampling.py)用独立 CPU 随机数流重放二选调用动作，并重放由已记概率能唯一确定分布的终答。输入为真实轨迹、种子、断点和训练选项数，输出每项覆盖数和随机数状态一致性。

[交互 GRPO 终评集成测试](../tests/test_interactive_grpo_endpoint.py)用两道程序构造的题走实际路由、组合和评分入口，核对一次路由纠错、一次回答纠错的独立计数及跳过工具时的输入隔离。

[轨迹奖励归因](../scripts/interactive_grpo_credit.py)从保存的采样动作及对数概率复算每题首次更新的请求、终答分数梯度，并比较实际奖励与纯答对奖励的调用方向。真实冒烟及正式结果分别写入运行目录的 `credit/smoke` 和 `credit/full`。

[GRPO 交付报告](../scripts/report_interactive_grpo.py)按种子从逐题表复算正确数，读取训练轨迹绘图，输出中文结论、成本和复核记录到运行目录的 `report/`。

[GRPO 成本复算](../scripts/interactive_grpo_cost.py)在 CPU 上读取实际采样路径、更新次数和封存的评测记录，按原图、裁剪与原处理器复算每个模型的前向及输入 token；冒烟和全量结果分别保存于运行目录的 `cost/smoke.json` 与 `cost/full.json`。

[GRPO 数据准备](../scripts/interactive_grpo_data.py)核验三份增强 Agent、原题清单和配平 LoRA，写入公开输入、动作与独立监督。[训练入口](../scripts/interactive_grpo_train.py)使用真实视图计算两步轨迹奖励、按批断点保存 GRPO 和匹配监督。[服务器控制器](../scripts/run_interactive_grpo.py)顺序调度冒烟、训练、审计和评测。[审计入口](../scripts/interactive_grpo_audit.py)独立复算采样结果及匹配权重。[评测入口](../scripts/interactive_grpo_eval.py)对冻结权重执行路由与回答交叉干预、逐题封存和来源配对统计。[单元测试](../tests/test_interactive_grpo.py)覆盖分数修正、奖励、概率比与输入隔离。NAS 运行目录（历史路径 `../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/`）保存协议、日志、断点和后续结果。

[增强 Agent 的交互 GRPO 实验方案](interactive_grpo_v2_plan.md)为当前执行设计。以冻结的强 Agent、配平语言 LoRA 和官方原题为输入，规定起点复现、两步策略更新、匹配监督、调用贡献检验、成本估算及最终交付。

[跨种子请求策略](../scripts/native_pooled_request.py)训练使用原图语义和分组动作收益的请求覆盖策略，读取真实缓存，输出按来源排除的选型及开发预测。[研究成绩](../reports/native_tool_readout_v1/metrics.json)汇总读出、组合及共享训练反馈的请求策略。读出运行（历史路径 `../artifacts/runs/request_readout_20261205T083204Z_pengxingchen-91/`）和分组请求运行（历史路径 `../artifacts/runs/pooled_request_20261205T083634Z_pengxingchen-91/`）包含训练工件和测试记录。

[工具调用与读出实验](../reports/native_tool_readout_v1/README.md)记录同请求下的 RL 与监督对照，以及叠加冻结语言回退后的贡献。逐题表与权重路径见报告。

[工具读出策略](../scripts/native_tool_readout_policy.py)使用真实原图和标记读出训练两动作策略，按训练来源排除选择配置，输出三种子盲预测。[冻结策略组合](../scripts/native_tool_readout_composition.py)在保留原回退路径时接入已验收语言权重的预测，输出请求与语言更新的分项比较。[工具读出单测](../tests/test_native_tool_readout.py)核验跳过、不可用、读出相同及有分歧时的执行条件。

[多轮训练结果](../reports/native_request_epochs_v1/README.md)记录训练数据量、动作收益、不同轮数、冻结选型和官方对照。[机器可读成绩](../reports/native_request_epochs_v1/metrics.json)包含调用和正确性计数、分项及配对区间。[多轮训练入口](../scripts/native_request_epochs.py)使用旧策略库与冻结双动作结果训练 RL/监督修正量；本轮运行目录（历史路径 `../artifacts/runs/request_epochs_20261205T021108Z_pengxingchen-91/`）保存检查点、训练记录、选择、逐题输出和测试。

[调用前 RL 全量测试](../reports/native_request_official_v1/README.md)汇总冻结 Agent、RL 与同输入监督的原题正确率、请求变化和逐题来源。[机器可读汇总](../reports/native_request_official_v1/metrics.json)记录三种子计数与来源配对区间。

[官方请求策略评价入口](../scripts/native_request_official.py)加载训练好的策略与真实官方缓存，从原图特征决定请求，重建冻结读出，封存全部选项后评分。本轮 NAS 产物（历史路径 `../artifacts/runs/request_official_20261205T013243Z_pengxingchen-91/`）保存协议、逐题数据、校验与测试日志。

[调用前 RL 开发实验](../reports/native_request_rl_v1/README.md)汇总线性残差策略、局部策略改进和同输入监督的逐种子动作、正确率与独立执行核验，含两个 NAS 运行入口。[研究资产校验索引](../reports/native_request_rl_v1/assets.sha256)绑定本轮策略、预测和复核运行。

[线性请求策略](../scripts/native_request_bandit.py)以真实配对动作结果训练准确率 RL、带成本 RL 与动作监督，输出策略、封存预测及配对统计。[局部请求策略](../scripts/native_local_request_rl.py)以原题文本及原图分数找邻居，在训练来源排除自身后选择参数，输出策略库和开发结果。

[请求路径重放](../scripts/replay_native_request_rl.py)从权重、原图分数、观察及工具回执重新执行开发请求，核对送给冻结读出的路径及答案。[请求策略单测](../tests/test_native_request_rl.py)检查反向奖励、来源排除及跳过动作的工具访问隔离。

[第一阶段证据交付](../reports/native_fallback_language_v1/evidence.md)为现行统一入口，用冻结三种子官方预测形成主表、路径与题类分项，并链接可核查的正反案例。

[方法图源文件](../reports/native_fallback_language_v1/pipeline.dot)记录训练和部署路径。[渲染后的 PNG](../reports/native_fallback_language_v1/pipeline.png)用于本阶段报告，由 Graphviz 从同目录 DOT 生成。

[第一阶段证据生成入口](../scripts/build_native_phase1_evidence.py)从冻结盲预测、输入索引、官方答案和案例图像复算计数与区间，生成逐题表和离线案例页。本次 NAS 输出（历史路径 `../artifacts/runs/phase1_evidence_20261203T022657Z_pengxingchen-91/`）集中保存逐题选项、案例来源、图片页面、复算与交付核验记录。

[冻结版本资产清单](../reports/native_fallback_language_v1/assets.sha256)是第一阶段现行方法在 NAS 的 SHA-256 索引。从 checkout 根目录校验数据清单、归档权重、配置、策略、协议和评分输出；使用方法见同目录 README。

[三种子官方原题报告](../reports/native_fallback_language_v1/README.md)汇总训练、回退路径、发现与复验、真实整数、配对区间及 NAS 索引。

[回退路径官方复测](../scripts/native_fallback_official.py)绑定既有官方视觉路由与训练权重，在原图回退路径上复算全部三个模型的回答差值，封存三种子后输出来源配对区间和分层成绩。

[冻结回退路径评价](../scripts/native_fallback_recount.py)复核完整配对训练，绑定既有视觉路由，按统一规则生成 RL／CE 的开发预测及分层、纠错与配对成绩。语言 LoRA 正式入口支持显式指定归档 SFT 种子。

[语言回答误改及换序诊断](../scripts/native_language_bias_audit.py)读取已封存开发预测与权重，在固定视图中重新评分二选项人物题的两种顺序；输出左右与视图分项、逐题分数变化、换序一致性。

[语言 LoRA 配对验收](../scripts/audit_native_language_pair.py)读取完成的运行目录，独立核对训练样本与更新次序、两组权重、开发预测、纠错致错及来源重抽样区间。

[正式回答语言 LoRA 对照](../scripts/native_language_pair.py)以固定视图与 Agent 为输入，用同一 SFT 初始化、相同训练顺序各训练 RL 及监督一轮，重载权重后保存两份开发盲预测及评分。NAS 位置见进度。

[回答语言 LoRA 功能检查](../scripts/native_language_update.py)从冻结 Agent 和 SFT 生成四种输入条件，检查原选项奖励和监督的更新、可训练张量身份及精确重载。NAS 位置见当前进度。

[正确性分歧路径训练](../scripts/native_mixed_reward.py)以训练标签识别奖励有差异的路径组，比较同条件 RL 与追加监督，在全分母完成来源留出、开发筛选和冻结终评；运行索引见当前进度。

[无标记诊断与候选重绘](../scripts/native_missing_marks.py)按完整训练题统计工具回执、核对替代缓存和传输坐标；保留有效的目标框、主体框以重绘仅辅助元素越界的候选，独立视觉审核回执另存 NAS。

[训练错题几何诊断](../scripts/native_error_geometry.py)对齐原题评分、真实观察和机器审核框，输出逐种子错题视图分项、框重合情况及全训练分母的一致改答对照。

[正确选项概率诊断](../scripts/native_reward_audit.py)复现冻结预测、分层核算概率变化，并从监督回答头启动同权重 RL 与监督对照，输出开发结果及终评决策。

[原题选项更新](../scripts/native_option_residual.py)从冻结视觉与路径概率构造回答起点，训练正确性奖励和交叉熵两个线性回答头，导出权重、开发预测及终评决策。见进度中的 NAS 目录。

[视觉投票改答检查](../scripts/native_visual_veto.py)读取既有来源留出预测与冻结视觉投票，对 RL 和继续监督施加同一改答条件，输出纠错、误改与开发决策。运行目录见进度。

[共享路由更新](../scripts/native_shared_residual.py)读取冻结训练特征及开发评分，按来源留出学习三种子共用的 RL 更新和匹配监督更新，输出逐种子纠错、致错、冻结权重与终评决策。现行实验记录见进度。

[官方测试入口](../scripts/test_frozen_warm_router.py)从冻结 SFT、路由与工具记录生成并封存预测后评分。[简化路由对照](../scripts/native_disagreement_trial.py)读取旧测试中间结果和训练、开发特征，冻结开发选型，再输出三个种子的预测和官方评分。两个入口均为现行实验的复现脚本，NAS 运行目录见进度。

[冻结路径策略预测](../scripts/predict_frozen_native_router.py)直接加载发布的压缩权重，从上游增强 Agent 的无答案特征产生四列路径答案，同时绑定输入和权重的 SHA。

## 保守路径选择诊断

[冷启动](../scripts/native_expert_bandit.py)在训练来源间交叉拟合。[监督热启动](../scripts/native_warm_router.py)保存逐折判分、完整头和开发盲预测；紧凑结果含方法、NAS 索引及逐题路径答案。[结果报告](../reports/native_warm_router_v1/README.md)

## 训练来源上的全图与局部细节

[后台交付](../scripts/publish_native_detail_probe.py)等待已核验的训练进程退出，复算逐题结果和来源区间，更新[正式报告](../reports/native_detail_probe_v1/README.md)并核实远端提交。正式报告在评分完成后生成。

[诊断入口](../scripts/native_detail_probe.py)读取冻结的部署几何和三条独立链，输出可重建的合成视图、逐换序分数、留源决策和来源配对区间。NAS 目录在[进度](progress.md)登记。

## 增强关节与足端的完整链

- [公共几何与 22 维特征](../scripts/native_joint_evidence.py)（现行）。从公开原题、原门控、全部循环读取与实际盲足坐标得到可稽核的父答案、调用成本和语言回答头输入。
- [训练、冻结与无答案开发预测](../scripts/run_native_joint_evidence.py)（现行）。使用 `prepare / smoke / run RUN`，复核三条上游，训练全部六个头，保存权重、记录及源绑定。
- [完整分层开发评价](../scripts/report_native_joint_evidence.py)（现行库）。由运行入口于全部预测冻结后调用，给出逐题、纠错致错、命中/回退、原方法与来源组种子均值区间。
- [CPU 双上游事件](../scripts/handoff_native_joint_evidence.py)（现行）。输入专属目录、上游链 PID 和公共观察 PID，进程退出后核实其终态，有限恢复后启动研究与发布。
- [终态发布器](../scripts/publish_native_joint_evidence.py)（现行）。读取完成目录，核验全部预测和单测，压缩逐题及头记录、提交并验证本分支 SHA。
- [增强证据回归测试](../tests/test_native_joint_evidence.py)（现行）。核对角色、并列均分、总体标准差、无标记屏蔽、父回退、源级分母以及 RL/监督比较。
- [增强完整链交付](../reports/native_joint_evidence_v1/README.md)（现行）。[逐题表](../reports/native_joint_evidence_v1/dev_questions.tsv)记录 556 道原题在三个种子下的全部答案。[指标](../reports/native_joint_evidence_v1/metrics.json)给出来源配对区间、工具命中与分题型纠错致错。[资源清单](../reports/native_joint_evidence_v1/resources.json)绑定 NAS 轨迹、冻结预测和完整测试。种子子目录保存六个可重载回答头，`preparation/` 保存预登记协议、实样检查与上游工具成本。
- `artifacts/runs/native_joint_evidence_*/`（NAS生成）。保存独立事件、实际逐步训练和无答案预测、评分时钟、完整测试与发布回执。

## 三个独立上游的完整链复验

- [独立权重与双视图评分](../scripts/native_chain_scores.py)（现行）。读取三种子冻结权重和公共图像身份，计算原图、真实标记与所有循环顺序的每题分数，独立绑定模型和配置。
- [门控、回答头与开发复算](../scripts/native_chain_analysis.py)（现行）。从各自的训练分数拟合父策略和 RL/CE，预测冻结后输出分层计数、逐题表及来源组配对区间。
- [完整实验控制器](../scripts/run_native_chain_replication.py)（现行）。从本 checkout 运行 `prepare / smoke / run` 并传入结果目录和既有视觉资源目录；正式阶段再指定上游 SFT 目录。保存阶段状态、物理前向与权重回执。
- [有界进程交接](../scripts/handoff_native_chain_replication.py)（现行）。输入三个目录及上游实际 PID，在 tmux 中监听内核进程句柄，核对三份冻结权重后调度顺序单卡计算；无卡或超时保存退出。
- [最终结果发布](../scripts/publish_native_chain_replication.py)（现行）。读取完成的 RUN，再次核验冻结预测、逐题成绩及单元测试，保存紧凑交付到本研究分支并核实远端 SHA。
- [独立链回归测试](../tests/test_native_chain_replication.py)（现行）。检查跨种子缓存混用、PEFT 配置、选项换序、失败回退、错误 PID 和综合稳定判据。
- `artifacts/runs/native_chain_replication_*/`（NAS生成）。上列程序产出的公开图像索引、逐权重原始打分、训练轨迹和冻结模型；早期功能 smoke 与正式 run 分目录。正式目录见进度。
- `reports/native_chain_replication_v1/`（Git紧凑交付）。准备阶段的 `preparation/` 保存协议、实样烟测、测试与进程句柄；正式结果完成后由发布入口添加指标、逐题记录和 NAS 内容哈希。

## 显式解剖证据与有限选项回答策略

- [语义证据读取](../scripts/native_semantic_evidence.py)（现行）。由研究入口将公开选项、已请求的真实工具几何与冻结回答分数变为可追溯的父答案及每选项特征。
- [共享回答头](../src/mirrorframe/native_outcome_bandit.py)（现行）。由训练入口调用。在相同初始选项分数上拟合强化学习或匹配监督的残差，返回可重载权重和每次实际采样。
- [三种子训练与盲预测](../scripts/run_semantic_gain_study.py)（现行）。输入独立 run、上游缓存和阶段，复现六组训练序列及奖励，冻结后产出无金标开发预测。
- [配对评分报告](../scripts/report_semantic_gain.py)（现行）。核实完整预测与冻结哈希后读取开发答案，输出三种子分组区间、TSV 与中文结论。
- [独立服务器控制器](../scripts/run_semantic_gain_chain.py)（现行）。通过实际进程句柄衔接上游缓存，在空闲 CPU 上执行 smoke、训练、预测、报告和单测。
- [证据读取测试](../tests/test_semantic_evidence.py)、[奖励与重放测试](../tests/test_outcome_bandit.py)、[统计报告测试](../tests/test_semantic_gain_report.py)（现行）。用合成样本测试请求隔离、语义换序、训练与奖赏真实性、分母与区间。
- `artifacts/audits/prospective_inventory_20261124T155616Z_pengxingchen-91/`（NAS 生成）。audit.py、metadata_summary.py 和 verify_evidence.py 核对公开题记录与已登记图像，files.json 绑定原件与逐项处置；不用于答案监督或调参。
- `artifacts/runs/semantic_gain_*/`（NAS 生成）。控制器、六组回答头、原始逐步训练记录、冻结信息与开发逐题交付由以上入口产生。

## 原题视觉工具增量实验

- [双视图概率门控](../src/mirrorframe/native_gain_gate.py)（现行）。由评估入口调用，输入同题换序分数，按训练来源拟合调用和采纳决策，返回可重载的规则及逐题动作。
- [冻结 SFT 换序评分](../scripts/score_native_gain_gate.py)（现行）。传入独立 run 和阶段，读取原图及同源 Gemini 观察，生成可中断恢复的训练、开发双视图分数与重放记录。
- [训练与开发核验](../scripts/eval_native_gain_gate.py)（现行）。传入同一 run 和阶段，按来源交叉拟合、冻结规则，在全体开发题计分，输出逐题表、配对区间和中文报告。
- [服务器运行入口](../scripts/run_native_gain_gate.sh)（现行）。以 bash 传入独立 run；依次执行训练侧诊断、真实评分、门控拟合、开发验收和单测。
- [门控行为回归测试](../tests/test_native_gain_gate.py)（现行）。以合成数据检查换序、训练来源隔离、模型重载、真实调用时机与回退。
- `artifacts/runs/native_gain_gate_*_*/`（NAS 生成）。由以上入口写入。输入清单、权重与源码身份、双视图分数在 run 根目录和 scores，门控、分组结果和逐题表在 gate 与 delivery。

## 统一原题研究结果

- [统一实验报告及逐题结果](../reports/unified_closed_loop_v1/README.md)（已发布）：report_unified_closed_loop.py 生成，含 556 道开发与 1107 道官方测试的 TSV、紧凑轨迹、来源组区间和 NAS 权重身份。

## 统一原题闭环

- [配平训练与交互优化入口](../scripts/unified_closed_loop_train.py)（现行）：以训练示范、困难题及真实观察为输入；prepare 固定身份，balanced、references、rl、ce 生成原题共享模型、逐步轨迹和可恢复状态。输出独立 NAS run。

- [开发与终点评价](../scripts/unified_closed_loop_eval.py)（现行）：读取冻结模型、官方输入与真实观察；分开生成动作、回答、启用复验的判定、终评冻结记录及成绩。
- [全流程核验与报告](../scripts/report_unified_closed_loop.py)（现行）：复算逐轨迹奖励、视图配对、来源组区间、原顺序与循环成绩；输出含紧凑原始记录的 NAS delivery。
- [服务器端续接](../scripts/run_unified_closed_loop.py)（现行）：在 tmux 顺序执行准备、SFT、交互训练、开发、预登记的种子复验、终评、核验与完整单测；传入新 run 即可从头执行，或用首段训练进程身份续接已启动任务。
- [统一闭环测试](../tests/test_unified_closed_loop.py)（现行）：验证配平对动作与回答梯度的影响、在线终答奖励、匹配监督视图、失败回退与循环计分；使用确定性 CPU 小模型对生产训练循环制造中断并逐项核对恢复后的抽样、下一步梯度与优化器状态。

## 统一视觉 Agent 主线（现行规划）

- [实施计划](implementation_plan.md)：从既有训练资产推进轨迹构造、统一 SFT、交互 RL 和冻结复评；含每阶段交付、恢复及下一会话入口。
- [实验协议](experiment_protocol.md#统一视觉-agent-的训练与评价)：给定训练双路径和真实观察，定义示范／困难题分类、共享动作、奖励与分组评价。
- [当前进度](progress.md)：按阶段记录实际完成状态及未运行项，用于跨会话接手。

## 原题四选一 RL

- [动物域路由复算](../scripts/audit_native_animal_route.py)（现行）：读取冻结公开类别、两组逐题 logits 和评分清单，输出单模型切换的完整全题成绩、纠错与配对区间。
- [实际回答器重放](../scripts/replay_native_domain_policy.py)（现行）：在冻结的工具视图上用真实权重执行人物起点／动物 RL，核对逐题预测与缓存复算。

- [四选一 RL 和监督对照](../scripts/native_four_choice_rl.py)（现行）：prepare 冻结方案，train、evaluate 从匹配种子 SFT 训练和重载回答器，report 在完整验证集复算各方案。
- `artifacts/runs/native_four_choice_rl_20261122T060620Z_pengxingchen-91/`（NAS 生成资产）：协议、分组轨迹、步骤记录、权重、分数和报告输入。

- [换序一致性的起点对照](../scripts/native_domain_order_control.py)（现行）：真实计算起点的换序选项分数，复算全题与动物 RL、匹配 SFT 在全部顺序均正确的题数。
- [换序推理与汇总](../scripts/native_rl_option_order.py)（现行）：prepare、infer、report 读取冻结视图与历史权重，在 native_order_rl 运行目录生成真实换序 logits、全对率与平均分数。
- [选项对齐测试](../tests/test_native_order_pooling.py)（现行）：在二选一和四选一的所有循环偏移中验证语义对齐。

## 原题固定路由回答训练

- [三种子验证交付](../reports/native_answer_rl_v1/README.md)（现行）：方法结论、六组原始分数与逐题对照，审计文件绑定 NAS 权重和轨迹。由训练评分及报告入口生成。

- [训练路由与观察](../scripts/native_answer_rl.py)（现行）由控制脚本调用，使用冻结的原题 SFT 和既有工具，输出训练题的路由、API 记录、候选和标记。
- [训练和评价](../scripts/train_native_answer_rl.py)（现行）读取冻结原题视图，用 bind、smoke、train、eval、report 依次生成资产绑定、真实权重、逐题轨迹及比较成绩。
- [报告与权重复核](../scripts/report_native_answer_rl.py)（现行）读取完整运行的模型、轨迹与逐题字母，在指定新目录写入中文比较报告及哈希。
- [运行入口](../scripts/run_native_answer_rl.sh)（现行）从任务 checkout 传入 NAS 运行目录和 assets 或 compare；顺序执行，输出位于各个独立任务目录。
- `artifacts/runs/native_answer_rl_20261121T060227Z_pengxingchen-91/`（NAS 生成资产）含协议、候选、逐题路由、模型和验证输出；权重与运行状态按训练种子和方法分开。

## 原题工具路由验证

- [验证交付](../reports/native_tool_val_v1/README.md)（现行）：包含逐题选项分数、使用记录、成绩、成本和 NAS 观察索引。由观察、推理及评分入口生成。

- [观察入口](../scripts/annotation/native_tool_val.py)（现行）：以选定目录依次运行 prepare、candidates、api；读取冻结验证输入，输出真实候选、匿名标记、审查与调用记录。
- [路由与裁剪测试](../tests/test_native_tool_validation.py)（现行）：用合成选项与不可见目标几何校验归一化路由分数和裁剪范围。
- [推理及评分](../scripts/eval_native_tool_val.py)（现行）：同一运行目录使用 infer、score；生成同裁剪双视图回答，和已保存的 SFT 直答合并，输出逐题数据、选型、成绩与成本。
- `artifacts/runs/native_tool_val_20261121T024424Z_pengxingchen-91/`（生成，NAS）：本次运行协议、图像与工具记录、评价及测试日志。

## 原图 SFT 验证

- [验证推理入口](../scripts/eval_native_sft_v1.py)（现行）读取冻结的验证原题、原图和最终 LoRA，生成两组逐题选项分数和官方评分。用法见模块说明。
- [逐题复算入口](../scripts/report_native_sft_val.py)（现行）读取已完成的推理目录，以逐题分数复算成绩、纠错、致错和按来源抽样的差值区间。
- [验证交付目录](../reports/native_sft_val_v1/)（生成记录、现行报告）收录运行协议、逐题预测、官方成绩、复算结果与中文解读；运行命令与 NAS 路径见目录说明。

## 冻结原题训练集并启动 SFT

- [原题 SFT 入口](../scripts/train_native_sft_v1.py)（现行）：使用 spatialframe 环境及本 checkout 的 PYTHONPATH=src，参数为新的输出目录，可加 --smoke；核验固定清单与图像，训练语言 LoRA，输出协议、逐步记录、最终权重和哈希。
- `artifacts/runs/native_sft_v1_20261120T145921Z_pengxingchen-91/`（生成，NAS）：含运行脚本快照、console.log、unittest.log 及独立的 smoke、train 目录。

## 内部划分复查：新版训练清单

scripts/annotation/reaudit_native_train.py（活动）从官方原题、来源分组、保护记录和 v1 验收表生成[858题复查与新版训练清单](../data/annotations/native_final_review_v2/README.md)；新目录批量索引输入、金标、标注索引、来源、逐题复查及哈希。

## 2026-11-20 原题最终验收完成

[发布入口](../scripts/annotation/publish_native_last_review.py)读取冻结上游、NAS 回执和完整验收 run，经独立复算、按题绑定标注与官方金标后输出[最终复标验收与可训练清单](../data/annotations/native_final_review_v1/README.md)。目录按批包含通过索引、监督与输入、全库处置、分组和哈希；历史版本保留。

## 最后一轮原题复标的独立核验入口

[scripts/annotation/check_native_last_review.py](../scripts/annotation/check_native_last_review.py)：在任务环境传入真实 run 目录；运行中从已落盘回执核对恢复候选数，结束后独立复算抽查与扩查、分母、官方金标与可训练交集。只读，不重发 API。

## 2026-11-20 原题最后一轮复标

scripts/annotation/native_last_review.py（活动）读取已完成两批原题回执与冻结输入，用第三方 API 做最后一轮像素标注、独立审核、分组验收，输出处置与训练子集；运行及恢复见[最后一轮复标与验收](../data/annotations/native_official_full_review_v1/README.md)。

## 全官方训练集覆盖标注

[全覆盖复标协议](../data/annotations/native_official_full_review_v1/README.md)：scripts/annotation/relabel_official_all.py 提供 prepare/follow/report，输入官方原题和 v2/v3，输出互斥覆盖表、补标队列及 NAS 逐题处置。

## 官方训练原题复标 v3

[官方训练池与复标队列](../data/annotations/native_official_v3/README.md)：scripts/annotation/extend_official_pool.py（活动）从官方三份题表、v2 与隔离记录生成训练输入、官方金标和逐图处置；relabel 子命令生成独立 NAS 视觉复核记录。

## 已标注图上的官方原题扩充（v2）

[扩充版原题清单](../data/annotations/native_official_v2/README.md)（活动）：已发布训练图上的官方原题输入、独立监督、来源、排除表和文件哈希。scripts/annotation/native_official.py 的 expand 子命令从库存及官方题库生成此目录，旧 freeze/score 入口保留。

## 原题清单与评分器（活动）

[生成及评分入口](../scripts/annotation/native_official.py)从官方题库及项目保护记录生成分离的输入、金标、来源及排除表，并读取逐题预测评分；[评分测试](../tests/test_native_official.py)覆盖换序、无效、重复与缺失预测。生成文件按目录登记，命令、来源和校验见[冻结清单与验收报告](../data/annotations/native_official_v1/README.md)。

## 论文任务选择调研（2026-11-19）

[docs/mirrorqa_native_pipeline_research.md](mirrorqa_native_pipeline_research.md)（现行研究设计）：供下一阶段建立原题清单、评分器及安排主实验时使用。输入为官方 MirrorQA 题表与评分实现、项目发布/训练清单、历史实测报告及相关论文；输出为任务决策、来源重叠证据、主比较与停止条件。

## 实验前最终清点资产（2026-11-18）

`scripts/annotation/prepare_native_inventory.py` 从发布表、冻结库存、原题库及绑定标注生成原题清单。在任务 checkout 执行 `PYTHONPATH=src python scripts/annotation/prepare_native_inventory.py 新目录`。活动目录 `data/annotations/experiment_inventory_v1/` 按用途分为输入、监督、逐图处置、哈希清单与中文 README；原图和审核明细保留在 NAS。

## 全库存最终数据集（2026-11-18）

`data/annotations/pipeline_full_release_v1/` 包含按人物与动物分开的公共输入、监督、工具观察、来源、排除理由和文件哈希。以 [README](../data/annotations/pipeline_full_release_v1/README.md) 和中文 report_zh.md 为读取入口；review.html 提供逐题页面，verification.json 保存独立核验摘要。图像及详细 API 回执保存在 NAS，位置见 manifest.json。

## 全库存发布入口

- `scripts/annotation/audit_full_release_api.py` 根据候选清单冻结抽查队列并调用第三方 API 独立作答，保存逐项回执、分歧扩查与剔除决定。
- `scripts/annotation/publish_full_release.py` 根据候选表、API 原始回执和跨划分来源检查发布数据表、README 和逐题查看页面。
- `tests/test_publish_full_release.py` 用小型验收夹具检查剔除操作在题目、监督、观察三表一致生效，以及历史回执发生变化时的拒绝行为。

- `scripts/annotation/compile_last_retry.py` 从冻结库存与最后一轮双请求结果编译新增题目、监督及处置记录。
- `scripts/annotation/reconcile_release_observations.py` 从已审核快照、新增题和真实工具 run 生成带哈希的逐题观察表，应用与当前图像匹配的撤回记录。
- `scripts/annotation/build_full_release.py` 从库存、编题结果、观察索引和审查记录构建按人物／动物分开的发布候选表。
- `scripts/annotation/render_full_release.py` 读取发布目录，检查清单哈希、库存覆盖与题目对应关系，生成本地逐题页面。
- `scripts/annotation/compile_human_tool_expansion_review.py` 按完整组将视觉检查决定绑定到实际观察。回归测试为 `tests/test_human_tool_expansion_review.py`。
- `scripts/annotation/finalize_full_human_tool_review.py` 根据组内盲核与扩查移除问题对、撤回错位观察，输出候选快照。回归测试为 `tests/test_finalize_full_human_tool_review.py`。
- `artifacts/pipeline_full_v1/repair_v2/last_retry_compiled_v1/` 保存最后一轮编题记录。对应新增人物工具资产位于 `artifacts/runs/20261118T062717Z_pengxingchen-91_last_retry_human_tools/`。


GPU驻留运行记录：`artifacts/trajectory_sft_v1/gpu_hold.json` 保存驻留主机／进程／GPU UUID、脚本校验值及实际终态（Git跟踪；用户已取消驻留，不自动重启）；`artifacts/runs/*gpu0_hold*/`（含早期20261015_gpu0_hold_pengxingchen-91目录）包含一次性驻留脚本与实时状态；当前run由gpu_hold.json指向，历史异常退出身份及重启记录保存在同一trajectory_sft_v1目录（NAS运行产物），输入固定GPU UUID，输出状态JSON，供后续同卡交接，不是系统独占锁。


## 动物补偿收口与人物全量接续

|路径|用途、使用与输入输出|状态|
|---|---|---|
|artifacts/pipeline_full_v1/repair_v2/animal_completion_audit.json、animal_completed_results.jsonl|冻结1124工具队列/逐项结果/实际渲染哈希→完整计数、失败分类及NAS结果索引；只证明计算与记录核对，不代表最终视觉验收|generated|
|artifacts/pipeline_full_v1/repair_v2/human_smoke_review.json、human_full_launch.json|四题原图/实际观察助手检查、身份哈希→888题全量接续决定、tmux/主机/PID/源码配置追溯；不伪造人工来源|generated|
|artifacts/runs/20261117T043343Z_pengxingchen-91_full_human_tool_repair_v1/api_v1/launch_full.sh、full_status.json、full_console.log、items/、views/|冻结公共题和真实候选→四并发API选择/实际渲染审核与失败回退；tmux运行，完整图像与原始响应保留NAS，compact入口见human_full_launch.json|generated/NAS|


## 全库存实际助手视觉抽查

|路径|用途、使用与输入输出|状态|
|---|---|---|
|artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/|固定组样本/扩查累计1830张真实原图（batch01—189，198/198固定样本；重复检查单列；含389项既有队列及627项新增队列预检、剩余固定抽样清单）→绑定标签与图片哈希的助手检查记录、错误/待核分类、15/201完成核验与627公共题后台重核计划、33既有生成题独立来源及修订计划、去重排除记录、配置/指针、443测试；不伪造人工确认，不发旧答案给API；保留准备失败的缺id队列；open_findings待修订项和partial_review_audit真实哈希检查，不是最终接收|generated|
|artifacts/runs/*_assistant_review_retry_v1/、*_assistant_review_retry_v2/|复用verify_full_coordinate_labels.py，冻结原题公共队列/源码→后续独立API标签；v1已完成15项、v2已启动201项四并发独立盲核，NAS保存|generated/NAS|


## 后续修复覆盖层汇总

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/assemble_full_repair.py（扩展）|--label-overlay RUN与--human-tools API_RUN可重复；冻结队列/配置、图片/原题身份核对后合入独立标签和真实工具，未完成仅允许preview，不写旧run|active|
|tests/test_full_repair_assembly.py（扩展）|验证修订标签不得改原题、工具结果绑定同一图片/问题、真实失败保留|active|
|artifacts/pipeline_full_v1/repair_v2/overlay_preview_audit.json、overlay_assembly_tests.log|5837库存/7089题/173待盲核/236工具缺项真实检查，443完整测试记录|generated|
|artifacts/pipeline_full_v1/repair_v2/overlay_preview_20261117T0514Z/|运行中逐项只读预览、监督分离、198组绑定；非最终发布，完整文件NAS保存|generated/NAS|
|artifacts/pipeline_full_v1/repair_v2/overlay_completed_20261118T0600Z/|5837张权威候选快照：5600张可用语义标签、237张未解决、8454题；含输入/监督/观察隔离、alignment audit和按绑定annotation复算的未解决拆解；尚非最终接收|generated/NAS|
|scripts/annotation/build_missing_human_tools_queue.py|从候选快照的公共输入和缺项清单冻结人物工具队列；拒绝答案字段、重复ID、错图及非缺项，不读取监督标签|active|
|artifacts/pipeline_full_v1/repair_v2/missing_tools_20261118T0615Z/|1450道当前人物工具缺项的冻结队列、路由计数和来源绑定；880肢体、570面部|generated|
|artifacts/runs/20261117T221500Z_pengxingchen-91_full_missing_human_tools_v2/|880条完整实际检测候选、候选哈希和1450题API工具观察run；4题smoke完成，全量API在独立tmux运行，原始响应/渲染/失败保留NAS|generated/NAS|
|scripts/annotation/freeze_human_tool_review_plan.py|--run RUN；仅从冻结公共队列按源图去重，种子20260920每连续20张抽1张且尾组必抽，两道配对观察共同核查；写入review_plan.json|active|
|tests/test_human_tool_review_plan.py|验证源图配对共同抽样、20张分组、尾组和不完整配对拒绝|active|
|artifacts/runs/20261117T221500Z_pengxingchen-91_full_missing_human_tools_v2/review_plan.json|725张/1450题冻结视觉检查计划，37组，绑定队列哈希；助手来源、未验收|generated|
|artifacts/runs/20261117T221500Z_pengxingchen-91_full_missing_human_tools_v2/visual_review_assistant.json|冻结计划的增量助手视觉核验记录，绑定plan/result/实际观察哈希；明确非人工、evidence_verified=false，错误组才扩查|generated/active|
|scripts/annotation/audit_human_tool_api_run.py|--run RUN；终态只读核对1450题结果全集、输入身份、原图/渲染哈希、失败回退及汇总计数，写completion_audit.json；不调用模型或接受标签|active|
|tests/test_human_tool_api_audit.py|验证成功渲染、真实不可用、错题身份和伪造回退的审计边界|active|
|scripts/annotation/prepare_human_tool_review_expansion.py|--run TOOL_RUN --out NEW --group N；仅从冻结公共队列展开发生错误的20张源图/配对问题，不读取答案、监督或几何|active|
|tests/test_human_tool_review_expansion.py|验证扩查成员全集、每图两题和不完整配对拒绝|active|
|artifacts/pipeline_full_v1/repair_v2/tool_review_expansion_20261118T0701Z/|第8组题目有效性错误触发的20张/40题冻结扩查公共队列，绑定原队列、抽查计划和助手决定哈希；待主API退出后独立盲核|generated|
|scripts/annotation/run_human_tool_validity_review.py|prepare/run；原图＋两道公共问题→第三方API盲核主体/动作/目标是否唯一对应，不询问答案、不读取监督/旧几何；4并发、机器证据不自动接收|active|
|tests/test_human_tool_validity_review.py|验证valid必须三项均真且无issue，invalid/uncertain保留原因，拒绝答案等额外字段|active|
|artifacts/runs/20261117T230400Z_pengxingchen-91_human_tool_validity_group8_v1/|第8组20张独立题目有效性盲核run；已prepare并冻结模型/提示/源码，launch_after_main_audit.sh只在主任务完整审计通过后启动，无并发API|generated/queued|
|artifacts/runs/20261117T221500Z_pengxingchen-91_full_missing_human_tools_v2/launch_post_api_audit.sh|当前run专属后台接续器；每30秒只读检查full_status，只有原PID终态complete并退出后执行completion audit；失败不重启、不改结果|generated/active|


## 人物工具API接续与坐标冲突独立盲核

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/run_full_human_tool_repairs.py|prepare/run/sequence --run HUMAN_RUN；公共题和真实候选→独立选择、像素头部定位、实际渲染审核；前序终态与真实进程核对后小批接续|active|
|tests/test_full_human_api_repair.py|unittest；候选身份、全字段审核、前序完成且退出、远端归属检查|active|
|scripts/annotation/verify_full_coordinate_labels.py|prepare --plan PLAN --queue QUEUE --out NEW；run --out RUN；173冻结公共题→两次新盲核及有限裁决，不复用旧标签|active|
|tests/test_fresh_coordinate_verification.py|unittest；图像尺寸/像素提示和禁止旧标签缓存复用|active|
|artifacts/pipeline_full_v1/repair_v2/human_api_config.json、fresh_coordinate_config.json、followup_api_handoff.json、human_api_duplicate_probe.json、followup_api_tests.log|冻结配置/后续run指针、真实重复启动拒绝记录、441项完整测试；无密钥|generated|
|artifacts/runs/*_full_human_tool_repair_v1/api_v1/|API原始响应、归一化几何、实际渲染与审核、输入身份、状态/唯一调度锁；preexecution_revision保留零请求前配置修改|generated/NAS|
|artifacts/runs/*_full_coordinate_verification_v1/|独立盲核冻结公共队列、配置和源码；后续标签/状态原子保存；不接收旧答案或审核几何|generated/NAS|


## 坐标分歧诊断与人物工具补齐准备

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/diagnose_label_coordinate_conflicts.py|--run ORIGINAL --out NEW_JSON；旧独立标注→严格有界单位换算假设、来源绑定；不改标签、不自动接收|active|
|tests/test_label_coordinate_conflicts.py|unittest；单位假设不是接收，不消除答案分歧|active|
|scripts/annotation/prepare_full_human_tool_repairs.py|prepare --preview DIR --base RUN --out NEW；candidates --out RUN；标签收口后冻结公共人物题，按实际模型/图像/类别复用候选，必要时一张空闲GPU生成V3候选；无API/训练|active|
|tests/test_full_human_tool_repair.py|unittest；候选池图像/目标类别/实际模型来源匹配，禁止审核几何冒充检测结果|active|
|artifacts/pipeline_full_v1/repair_v2/coordinate_verification_queue.jsonl、coordinate_verification_plan.json|177单位冲突假设扣除4个已恢复候选→173冻结公共题；原题/既有生成题不变，source与队列哈希绑定；API未启动|generated|
|artifacts/pipeline_full_v1/repair_v2/coordinate_conflict_diagnosis.json|177个旧单位混用假设及原始阶段哈希，0自动接受；需用明确像素协议盲核|generated|
|artifacts/pipeline_full_v1/repair_v2/human_tool_repair_*.json、human_preparation_tests.log、human_candidate_audit.json、human_candidates_complete_status.json、labels_complete_*.json|人物候选132条实际完整性核验、队列运行指针/配置、435项完整测试及275标签完成状态/全库存预览摘要|generated|
|artifacts/runs/*_full_human_tool_repair_v1/|冻结公共题队列/源码快照、真实肢体候选和contact sheets、运行状态；NAS保留；头部API只列队未运行|generated/NAS|
|artifacts/pipeline_full_v1/repair_v2/labels_complete_preview_20261117T0431Z/|标签阶段完成后的候选/监督/缺项/198组绑定预览；动物工具仍在更新，不作为最终发布|generated/NAS|


## 全库存候选输入隔离与训练资格检查

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/audit_full_candidate_inputs.py|--preview DIR --inventory JSONL --isolation JSON --out NEW；候选输入/标签/原库存→嵌套监督字段排查、配对/原题选项核验、来源训练资格及解剖措辞待复核队列；不接收或改写标签|active|
|tests/test_full_candidate_input_audit.py|unittest；嵌套标签泄漏、原题选项例外、评价和近重复来源隔离|active|
|artifacts/pipeline_full_v1/repair_v2/input_audit_v1/|6868题预览的输入审计、3题措辞复核队列、训练资格预览及431项完整测试；非最终训练清单，生成器为上述脚本|generated|


## 全库存修复后的逐题身份核对与验收预览

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/assemble_full_repair.py|--base RUN --repair RUN --reconciliation DIR --out NEW [--preview]；原库存/旧run/166覆盖层/修复raw→分离候选输入、标签、观察引用、仅公共信息的缺工具队列及198组核查绑定；只读，不发布接收|active|
|tests/test_full_repair_assembly.py|unittest；同ID改题/改图拒绝复用，真实失败保持，历史嵌套status及view_path兼容|active|
|artifacts/pipeline_full_v1/repair_v2/review_preview*/|版本化全库存候选快照及资源哈希，NAS生成资产，正在运行时仅preview；v1为旧schema诊断，v3为当前预览；全部需在修复结束后重建|generated/NAS|
|artifacts/pipeline_full_v1/repair_v2/assembly_preview_audit.json|最新预览引用、整数计数与历史2600题的2494/106核对，非最终验收|generated|
|artifacts/pipeline_full_v1/repair_v2/assembly_initial_schema_failure.log|首次旧缓存view_path格式未适配的失败，保留真实诊断，后续已修复|archive/generated|
|artifacts/pipeline_full_v1/repair_v2/assembly_tests.log|428项完整unittest通过日志|generated|


## 全库存明确坐标与技术失败修复

|路径|用途、使用与输入输出|状态|
|---|---|---|
|src/mirrorframe/annotation_transport.py|原图→有哈希来源的压缩JPEG传输副本及真实发送尺寸；不裁剪、不改原图；供API修复入口调用|active|
|tests/test_annotation_transport.py|unittest；小图复用、大图等比压缩、原图不变、恢复缓存|active|
|artifacts/pipeline_full_v1/repair_v2/|紧凑smoke配置、阶段结果、实际助手工具检查、最终测试、全量启动/恢复指针；原始API和图片保留run目录|generated|
|artifacts/pipeline_full_v1/anchor_order_diagnosis.json|416几何分歧的旧缓存独立核查；7项仅双点顺序不一致，不自动接收标签|generated|
|scripts/annotation/repair_full_annotations.py|prepare/run --source OLD --out NEW --phase labels或tools；原缓存/公共图片问题→schema修复、有限API补偿、显式像素定位与独立审核；不改冻结runner|active|
|tests/test_full_annotation_repair.py|unittest；坐标单位/尺寸/越界、隐藏目标、schema无损转换|active|
|docs/pipeline_full_repair_v2_plan.md|证据、固定小批、全量顺序、API边界及验收要求|active|
|artifacts/runs/*_full_repair_smoke/及*_full_repair_v2/|修复入口生成的版本化raw/队列/配置/状态/视图/快照；NAS保留，紧凑交接另入Git；不代表最终接收|generated|


## 全量标注汇总修复与原因诊断

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/reconcile_full_tools.py|--run RUN --out NEW_DIR；读取冻结原始缓存，校验实际视图/审核哈希，生成166缺失人物汇总覆盖层及全量失败原因；不调用模型、不发布标签|active|
|tests/test_full_reconciliation.py|unittest；成功清除旧哨兵、拒绝不升级、审核失败不通过|active|
|docs/pipeline_full_reconciliation_v1_report.md|真实计数、修复边界和下一阶段执行顺序|active|
|artifacts/pipeline_full_v1/reconciliation_v1/|上述脚本生成的紧凑汇总、逐图诊断、技术补偿候选和测试日志；完整图片/raw仍在原NAS run；覆盖层待最终发布显式合入|generated|


## 千图只读数据交付审计

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/audit_pipeline_1k_delivery_data.py|--out JSON；正式数据/历史两种几何schema/来源图/助手签名→独立配对、分层、几何、像素和来源记录核验；不改工具运行输入，不证明工具已齐|active|
|artifacts/pipeline_1k_v1/delivery_data_audit.json|上述脚本的实际通过结果及完整文件哈希、审核来源计数，1300源/2600题/1008助手签名|generated|
|artifacts/pipeline_1k_v1/delivery_data_audit_initial_schema_diagnostic.json|保留初次schema假设不匹配的诊断，非当前验收结论；145嵌套坐标与927稀疏暴露索引经真实schema适配|archive/generated|
|artifacts/pipeline_1k_v1/delivery_data_tests.log|只读数据审计阶段完整unittest结果|generated|

## 千图V3观察缺项补齐

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/complete_pipeline_1k_tools.py|prepare/run/publish --out新目录 [--smoke]；原图/当前问题→冻结CPU V3真实观察，验证旧raw/配置/视图、复用2050题，缺项独立运行；只有完整正式run可发布，旧过时记录保留|active|
|tests/test_pipeline_1k_tool_completion.py|unittest；输入白名单、重复/冲突ID拒绝及成功观察视图哈希检查；不加载模型|active|
|artifacts/pipeline_1k_v1/tool_completion/|smoke/formal指针、配置/输入快照、smoke核验、完整测试及启动交接；实际运行状态以NAS run/status和进程为准|generated|
|artifacts/runs/*_pipeline_1k_v3_completion*/|输入身份/模型哈希、旧观察快照、实际新raw与V3图片、状态；仅末尾publish更新正式观察，无断点续跑；大产物NAS|generated/NAS|

## 千图最终补位与来源审查

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/audit_pipeline_1k_final_duplicates.py|--out新run；36个v5源对5800图进行原图/镜像SIFT检索，复用旧特征/几何模块，输出真实边和联系表|active|
|scripts/annotation/merge_pipeline_1k_final.py|PYTHONPATH=src运行；v2–v5签名标签/来源/检索审查→版本化v4来源图，组件与cohort分开，旧代表保留|active|
|scripts/annotation/compile_pipeline_1k_final.py|PYTHONPATH=src运行；当前来源图/签名标签→旧正式快照、冻结rank补额和页面核验；配额满时只读退出|active|
|data/annotations/pipeline_1k_sources_v5/source_isolation_v4.json|最终来源图，330源/121审核、100有效组件代表/5备用，输入哈希绑定；旧图保留|generated|
|artifacts/pipeline_1k_v1/final_source_relations/|14来源对照元数据/图像哈希及实际助手决定、审计；联系表NAS，无伪造人工确认|generated|
|artifacts/pipeline_1k_v1/final_duplicates_*|检索启动/终态日志、25条raw边/实际视觉判定/独立审计；完整检索库存、源码、联系表在对应NAS run|generated|
|artifacts/pipeline_1k_v1/final_compile_*|正式1000/100/200编译/独立审计/浏览器/完整测试；截图NAS，未代表V3已齐|generated|
|artifacts/runs/20261108T195358Z_pengxingchen-91_pipeline_1k_final_duplicates/|5800图库存、源码、特征检索边/联系表/终态summary，244.748秒CPU检索|generated/NAS|
|artifacts/runs/20261108T195835Z_pengxingchen-91_pipeline_1k_final_compile/|入库代码、旧正式文件快照和哈希，证明旧记录不改写|generated/NAS|

## 千图v5五图真实预标注与助手标签

|路径|用途、使用与输入输出|状态|
|---|---|---|
|artifacts/pipeline_1k_v1/topup_remaining_preannotation/|既有preannotate_pipeline_1k_external入口，5题无答案packet→真实DINO/RTMW raw gzip、run/path_adapter、终态、几何预览哈希/审计及全测试；完整预览图NAS|generated|
|data/annotations/pipeline_1k_sources_v5/review_batch01/|5原图/真实姿态/修正叠图→4有效标签/1裁切排除、全组助手回执、尾组抽查和签名审计；来源隔离/正式入库待完成，human=null/evidence=false|generated|
|artifacts/runs/20261108T195001Z_pengxingchen-91_pipeline_1k_topup_remaining_preannotation/|终态真实预测/模型身份/源码及路径适配；NAS保留，紧凑记录镜像到上述预标注目录|generated/NAS|

## 千图v5剩余候选与筛查

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/acquire_pipeline_1k_topup_remaining.py|--out新目录；原v4冻结队列扣除已尝试91项→44项按序获取，核对版本/尺寸/跨批哈希，失败保留，不重试旧项|active|
|data/annotations/pipeline_1k_sources_v5/|获取入口生成；冻结44队列、36成功/8失败、元数据/config/源码/summary；清单Git，图片及失败字节NAS；未接收|generated|
|artifacts/pipeline_1k_v1/topup_remaining_sources_*|tmux启动身份、终态日志、44项独立哈希/尺寸/冻结顺序审计与测试；无GPU/训练|generated|
|artifacts/pipeline_1k_v1/topup_remaining_screening/|36图快照及9实际查看表的哈希、助手筛查、5题无答案预标注packet/summary；表图NAS，不等于正式标签验收|generated|
|artifacts/pipeline_1k_v1/topup_remaining_screening_tests.log|最终初筛数据阶段完整unittest结果|generated|

## 千图v4正式入库续接

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/annotation/merge_pipeline_1k_topup.py|PYTHONPATH=src运行；复用旧merge_groups，v2/v3/v4下载/签名标签/来源及检索决定→版本化组件/cohort图，旧代表不替换|active|
|scripts/annotation/compile_pipeline_1k_topup.py|PYTHONPATH=src运行；v3来源图和已签名多批标签→快照、按冻结rank填训练配额、正式清单/页面/核验；无新名额时只读退出|active|
|tests/test_pipeline_topup_cohorts.py|unittest；组件和cohort合成案例→跨组件同集合不误删代表、保留旧cohort ID、冲突拒绝检查|active|
|data/annotations/pipeline_1k_sources_v4/source_isolation_v3.json|合并入口生成；294源/116审核的身份绑定图、96有效代表、5备用及train-only cohort；旧版本保留|generated|
|artifacts/pipeline_1k_v1/topup_compile_*|编译/独立复算/浏览器与全测试记录，绑定999/100/200实际状态；页面截图留NAS|generated|
|artifacts/runs/20261108T194002Z_pengxingchen-91_pipeline_1k_topup_compile/|编译器源码、原正式文件tar快照及哈希；NAS保留，用于恢复及旧记录不变审计|generated/NAS|

## 固定路由回答RL v2

|路径|用途、使用与输入输出|状态|
|---|---|---|
|src/mirrorframe/answer_bandit_v2.py|prepare/train/evaluate/online入口；旧资源→冻结408/104/72、配置与选择规则|active|
|src/mirrorframe/answer_bandit_v2_train.py|入口调用；固定Init/路由→真实RL/SFT训练、轮末权重、独立重载及dev raw|active|
|src/mirrorframe/answer_bandit_v2_online.py|online调用；六模型冻结→现场特征/工具及1512条D/R/RO回答|active|
|src/mirrorframe/answer_bandit_v2_report.py|finish调用；真实记录→全部候选/训练曲线/三种子源图区间/中文报告和页面|active|
|scripts/run_answer_bandit_v2.py|--output NEW_RUN；CPU四卡调度/24 GPU小时计费/选型冻结；不重试|active|
|scripts/audit_answer_bandit_v2.py|--run；独立重建输入/概率/采样奖励/权重/计数/源图区间，输出audit|active|
|scripts/finish_answer_bandit_v2.py|--run；计算结束后报告/审计/全测试/浏览器/文档/限时推送核验|active|
|tests/test_answer_bandit_v2.py|unittest；分割/种子/选择/多卡成本/真实梯度和源图统计检查|active|
|docs/answer_bandit_v2_protocol.md|用户批准科学矩阵、资源预算、选择规则和终点|active|
|docs/answer_bandit_v2_report.md|finish生成实际结果/失败和证据边界；运行完成后生成|generated|
|artifacts/answer_bandit_v2/|prepare/controller/finish生成协议、清单、分布、选型、冻结、紧凑raw、曲线/逐题页面、审计和资源索引；compact Git|generated|
|artifacts/runs/*answer_bandit_v2*/|controller生成独立worker目录/源码快照/adapter/现场观察/完整日志；NAS transfer-required|generated|

## 冻结回答模型的独立路由

|路径|用途、使用和输入输出|状态|
|---|---|---|
|src/mirrorframe/decoupled_router.py|prepare/collect/evaluate/live：公开原图/问题→固定模型特征、D/T/O及真实路由生成；模型不更新|active|
|src/mirrorframe/router_head.py|--run：fit-only真实反事实收益→Router/Shuffle匹配小型头、优化记录、保存重载；提供路由概率|active|
|scripts/run_decoupled_router.py|单卡顺序smoke/collect/CPU fit/校准/实际在线；新UTC+host运行，失败不重试|active|
|scripts/audit_decoupled_router.py|完整run→CPU token/隐藏向量投影/像素/独立NumPy优化器/路由/评分/区间核验及紧凑归档；--run|active|
|tests/test_decoupled_router.py|合成模型状态和收益→公开特征、路由概率及非零训练测试；unittest|active|
|docs/decoupled_router_v1_report.md|完整fit/validation/校准/在线结果及归因/稳定性限制；audit/transitions/runtime复现为证据|active / completed|
|docs/decoupled_router_v1_protocol.md|架构、fit/validation隔离、固定超参数/控制/开发门槛及RL限制预登记|active / frozen|
|artifacts/decoupled_router_v1/|prepare生成清单/投影/绑定/协议，fit生成小型head和步骤；运行/审计生成紧凑记录、纠错致错、在线复现、资源索引及报告|generated / compact Git|
|artifacts/runs/*decoupled_router_v1*/|完整raw、隐藏向量、视图、源码快照和日志；由runner生成，不支持推理恢复|generated / NAS|

## 单回合匹配动作学习

|路径|用途、使用和输入输出|状态|
|---|---|---|
|src/mirrorframe/single_turn_agent.py|prepare/train/reload/evaluate/live：冻结教师→独立训练、保存重载、公共动态调用及校准/真实在线raw|active|
|scripts/run_single_turn_agent.py|单卡顺序smoke/重载/两组训练/三模型校准/真实在线；UTC+host新run，失败不重试|active|
|scripts/audit_single_turn_agent.py|完整run→独立权重/输入token/像素/实际后端/评分/区间与匹配训练核验、紧凑归档；--run|active|
|tests/test_single_turn_agent.py|mock公共输入→自主动作路由、预算、不可用与末步非零LR测试|active|
|docs/single_turn_agent_v1_report.md|实际匹配训练/校准/在线结果、失败机制界限和下一路由学习方向；audit/diagnosis为证据|active / completed|
|docs/single_turn_agent_v1_protocol.md|一次匹配训练预算、评价与开发收益门槛预登记|active / frozen|
|artifacts/single_turn_agent_v1/|prepare生成固定训练顺序/校准/在线清单、协议；launch/测试/紧凑训练与推理核验、实际后端raw、事后助手图像复核、诊断/资源索引报告|generated / compact Git|
|artifacts/runs/*single_turn_agent_v1*/|runner生成训练步骤/完整权重、实际raw/图像/source_snapshot；不支持推理恢复|generated / NAS|

## 单回合动作教师（2026-11-05）

|路径|用途、使用和输入输出|状态|
|---|---|---|
|src/mirrorframe/single_turn_teacher.py|prepare/run/build：公共图像问题→冻结256题D/T/O/A真实教师、严格视觉机会及两组匹配槽；gold只在离线监督|active|
|scripts/run_single_turn_teacher.py|单卡顺序smoke/formal，UTC+host新run、进程与失败记录；无等待/自动重试|active|
|scripts/audit_single_turn_teacher.py|--run/--smoke-run：真实raw→独立解析计分、processor逐token/像素重建、匹配监督槽核验和紧凑归档|active|
|tests/test_single_turn_teacher.py|公开输入白名单、严格机会、掩码和匹配不可用控制测试；unittest|active|
|docs/single_turn_teacher_v1_report.md|教师真实结果、视觉/提示差异、匹配槽、成本/限制及后续训练交接|active / completed|
|docs/single_turn_teacher_v1_protocol.md|教师阶段设计、预登记加权/探索门槛和后续RL证据要求|active / frozen|
|artifacts/single_turn_teacher_v1/|prepare冻结输入/绑定/协议；build生成匹配槽与机会清单；launch、紧凑raw和核验记录，generator为上述入口|generated / compact Git|
|artifacts/runs/*single_turn_teacher_v1*/|controller产生完整smoke/formal真实raw/图像/source_snapshot/日志；不支持推理恢复|generated / NAS|

## 工具接口修复候选（2026-11-04）

|路径|用途、使用和输入输出|状态|
|---|---|---|
|src/mirrorframe/relational_grounding_v2.py|完整单一JSON围栏→原v1严格位置解析；不改坐标、拒绝额外文本和多块；v2 probe调用|active|
|src/mirrorframe/relational_tool_probe_v2.py|prepare/run：继承v1逐字输入，冻结序列化兼容新版本，基础定位+V640六条件真实生成|active|
|scripts/run_relational_tool_probe_v2.py|tmux内v2 smoke→formal，失败保留，不自动重试|active|
|scripts/audit_relational_tool_probe_v2.py|v2实际run→CPU输入/位置/像素/独立评分与候选门槛/页面/紧凑归档；--run|active|
|scripts/check_relational_tool_probe_v2_page.py|Chromium及临时127.0.0.1 HTTP→160卡片/1120原文/全部图像核验和截图；结束关闭服务|active|
|tests/test_relational_grounding_v2.py|JSON外壳、错误保留、原v1不变和各条件提示一致性测试；unittest|active|
|docs/relational_tool_probe_v2_report.md|真实v1/v2结果、完整六条件/门槛/成本/复核/事后V3线索及下一动作学习依据；来源results与原始run|active / completed|
|docs/relational_tool_probe_v2_protocol.md|v1 smoke序列化失败及唯一v2兼容差异，原实验/门槛不改|active / frozen|
|artifacts/relational_tool_probe_v2/|v2 prepare冻结输入/协议，runner状态和审计报告/紧凑生成，预选几何复核contact图与manifest、CPU独立事后比较/成本/交付核验；继承v1资源身份|generated / compact Git|
|artifacts/runs/*relational_tool_probe_v2*/|v2完整真实生成/自动视图/源码/日志，定位失败仍保存；新run，不拼接v1|generated / NAS|
|src/mirrorframe/relational_grounding.py|公共原图/当前中文指称→严格自动位置框、标框/人物裁剪/无标记同尺寸图；由relational_tool_probe调用，无gold/侧别答案|active|
|src/mirrorframe/relational_tool_probe.py|prepare/run：冻结32题pilot+128题validation+8题smoke，基础VLM关系定位与V640六条件对照；精确输入/输出/自动图像记录|active / frozen protocol|
|scripts/check_relational_probe_inputs.py|冻结原图/历史V3与真实processor→CPU输入token/上下文预算预检JSON；--output，拒绝覆盖旧证据，不加载模型或预测新几何|active|
|scripts/run_relational_tool_probe.py|tmux顺序smoke/formal；协议→controller/日志；无可用定位不启动formal，不重试或等待GPU|active|
|scripts/audit_relational_tool_probe.py|完整run→CPU输入/原始位置/确定性图像核验、独立整数/区间、候选门槛和逐题页/紧凑归档；--run|active / execution pending|
|tests/test_relational_grounding.py|合成图像/问题与真实PEFT微型模型→关系保留、严格解析、图像控制、来源隔离、adapter恢复和机会门槛验证；unittest|active|
|docs/relational_tool_probe_v1_protocol.md|新工具机制、六条件、冻结抽样和放宽的探索门槛；说明后续RL所需证据|active / frozen|
|artifacts/relational_tool_probe_v1/|prepare生成selection/smoke/labels/bindings/protocol；CPU输入预检及三次资源检查记录就绪/阻塞，后续run/审计生成launch/compact/raw/报告；紧凑证据随Git，实际状态见progress|generated / compact Git|
|artifacts/runs/*relational_tool_probe_v1*/|runner真实定位与六条件推理、source_snapshot、自动views/旧V3规范图与完整日志；不支持推理恢复|generated / NAS|
|src/mirrorframe/tool_interface_repair.py|prepare/run：冻结原pilot及独立来源train验证集、两候选×D/T/O及旧D/T；公共图像问题/真实缓存→精确输入与生成记录|active|
|scripts/run_tool_interface_repair.py|tmux顺序smoke/formal；冻结协议→子进程状态/日志，不重试、不等待GPU|active|
|scripts/check_tool_interface_repair_page.py|已有Chromium+临时127.0.0.1 HTTP→256卡片/2048原文/全图像/24种过滤核验、截图；完成关闭服务|active|
|scripts/rebuild_tool_interface_repair_controls.py|冻结bindings及原图→仅补缺失控制PNG并核SHA；不覆盖差异文件、不改实验协议|active|
|scripts/audit_tool_interface_repair.py|完整run→CPU processor输入/图像/生成token核验、独立整数和区间、候选门槛、中文报告/逐题页/紧凑归档；--run|active|
|docs/tool_interface_repair_v1_report.md|真实八条件结果及人工撰写分析、成本/失败原因/下一建议；完整run→报告，链接审计与逐题页|active / completed|
|tests/test_tool_interface_repair.py|合成公共输入→无gold泄漏、真实不可用、匹配图像控制、确定性隔离抽样测试；unittest|active|
|docs/tool_interface_repair_v1_protocol.md|两候选、数据隔离、成本及后续门槛预登记；对应JSON protocol运行前冻结|active / frozen after prepare|
|artifacts/tool_interface_repair_v1/|runner准备的selection/labels/bindings/protocol、launch、后续紧凑raw与审计报告；review的18例助手观察、PIL接触图及原缓存query_traces按manifest绑定，不作人工真值或模型输入|generated / compact Git|
|artifacts/tool_interface_repair_v1/controls/|prepare以原图RGB/LANCZOS生成等尺寸无标记副本，bindings记录SHA；人工消融非工具产物|generated / NAS regenerable|
|artifacts/runs/*tool_interface_repair_v1*/|run与controller生成完整日志/raw/source_snapshot；launch定位；不支持推理恢复|generated / NAS|

## 公平教师与 Agent-v2（2026-10-31）

|路径|用途、使用和输入输出|状态|
|---|---|---|
|src/mirrorframe/agent_teacher_v2.py|prepare冻结V640/资源隔离/完整配置；teacher/evaluate/live调度独立推理|active|
|src/mirrorframe/agent_teacher_v2_eval.py|冻结原图/问题/模型→pipeline原样raw与成本、运行身份；由v2入口调用|active|
|src/mirrorframe/agent_teacher_v2_report.py|完整教师/评价raw及标签→独立机会核验、指标/CI、紧凑归档与中文报告/逐题页；teacher-audit/report调用|active|
|artifacts/agent_teacher_v2/token_smoke/check.py|一次CPU预检的保存源码；前8条已生成train raw/实际图像→token_smoke/result.json，只验证该范围，不算完整审计|generated evidence / retained|
|scripts/check_agent_teacher_v2_tokens.py|所有完整raw及实际图像→CPU重建独有processor输入、解码所有completion并核对未经修补；--run/--teacher，不加载模型权重|active|
|scripts/check_agent_teacher_v2_page.py|已有Chromium和真实页面→全图解码/原文/筛选核验与截图；临时127.0.0.1端口，完成关闭服务|active|
|scripts/continue_agent_teacher_v2.py|tmux内核实/观察同任务教师进程终态→单次匹配controller、报告和独立复算；无GPU等待/重试；--teacher-controller|active|
|scripts/audit_agent_teacher_v2.py|独立解析raw、整数/分组bootstrap及原始/最终LoRA逐张量对比→绑定核验JSON；--run|active|
|docs/agent_teacher_v2_report.md|真实计算后由report生成并补充五问结论、边界和验收链接的中文报告；输入为完整raw/审计|active / evidence report|
|src/mirrorframe/agent_teacher_v2_controller.py|完整teacher→两组smoke/reload/正式SFT及校准/dev/new/在线；单卡顺序子进程、源码freeze和终态；controller调用|active|
|src/mirrorframe/agent_teacher_v2_training.py|匹配两组2560槽→零贡献/有效目标日志、V640初始化、最终权重及保存重载验证；train/reload调用|active|
|src/mirrorframe/agent_teacher_v2_data.py|完整教师raw和训练标签→严格机会表、两组共同掩码2560槽；build调用|active|
|scripts/run_agent_teacher_v2_stage.py|tmux内运行teacher子进程；协议→GPU/host/命令/PID及终态，无重试等待器|active|
|tests/test_agent_teacher_v2.py|unittest；对抗输出/划分→严格正例、mask和隔离断言|active|
|docs/agent_teacher_v2_protocol.md|全流程预登记条件与结论规则；运行前冻结，读者按progress跟踪状态|active / frozen|
|artifacts/agent_teacher_v2/|v2入口/数据构建器/报告器生成协议、资源核验、用户要求、launch、两组dataset、teacher_audit页面/指标/题型×左右×可用性分层、共同初始化/源码核验、两组正式训练紧凑记录及control_compact_manifest/agent_compact_manifest、completed紧凑raw、results全指标/中文报告/页面/独立复算及浏览器/token审计、最终测试与交付核验；原始要求为只读副本|generated / compact Git|
|artifacts/runs/*agent_teacher_v2*/|v2阶段runner生成完整raw、source snapshot、进程日志及后续权重；按launch定位|generated / NAS|

## 2026-10-30 奖励小对照新增文件

|路径|用途与输入/输出|状态|
|---|---|---|
|src/mirrorframe/reward_pilot.py|prepare/diagnose/controller/train/evaluate/report入口；冻结资源→分层抽样、预算控制、独立run|active|
|src/mirrorframe/reward_pilot_training.py|由reward_pilot train调用；同Agent/真实缓存→精确prefix小规模RL；仅奖励/顺序/日程版本化|active|
|src/mirrorframe/reward_pilot_eval.py|由reward_pilot evaluate调用；最终adapter＋106校准题→318真实回答，不读dev进行推理|active|
|src/mirrorframe/reward_pilot_report.py|diagnose/report；旧轨迹/教师与新raw→来源绑定统计、配对区间、中文报告及逐题页|active|
|tests/test_reward_pilot.py|unittest；奖励中性、格式/内容区分、抽样隔离和实际LR日程|active|
|scripts/audit_pipeline_formal.py|独立CPU复算旧正式50单元/40比较，匹配冷启动样本及真实浏览器验证|active|
|scripts/finalize_reward_pilot.py|controller退出后单次CPU收尾；真实状态→测试/图像检查/文档/提交和限时push，不重启计算|active|
|docs/reward_pilot_v1_report.md|收尾脚本在实际结果产生后生成的中文报告；完成前不存在不冒称交付|generated after run|
|artifacts/reward_pilot_v1/|协议/抽样、离线诊断、测试、launch、紧凑raw、指标与页面；reward_pilot和审计脚本生成；原始完整run/权重按索引引用NAS|generated / compact Git|
|artifacts/runs/*reward_pilot*/|controller/子任务日志、初始化/源码快照、原始轨迹和最终adapter；按launch定位，不支持无损恢复|generated / NAS|
|artifacts/visual_agent_rl_v1/results/、completed/|旧正式冻结结果的报告、逐题页、紧凑原始记录；pipeline_report生成，audit_pipeline_formal独立复核|generated / Git|

## 手写文件

| 路径 | 作用 | 使用方式／输入输出 | 状态 |
|---|---|---|---|
| [src/mirrorframe/identity_diagnosis.py](../src/mirrorframe/identity_diagnosis.py) | 旧BASE/A/G/I错误结构CPU诊断 | python -m mirrorframe.identity_diagnosis --out新目录；标签/旧raw→冻结分组、指标、静态页、哈希 | active |
| [tests/test_identity_diagnosis.py](../tests/test_identity_diagnosis.py) | 严格解析、标签分组、配对迁移与source bootstrap测试 | unittest discovery；合成不完整/双错/类别输入→断言 | active |
| [docs/identity_diagnosis_v1_report.md](identity_diagnosis_v1_report.md) | 旧身份监督诊断中文结果与证据边界 | 读取既有raw统计和标签；指导匹配监督解释，不改新训练方案 | active |
| artifacts/identity_diagnosis_v1/ | 标签预定义groups、全子集metrics、200题cases、自含HTML、manifest及验收日志 | identity_diagnosis生成；图像只读核SHA，继承来源/evidence_verified=false，无新模型 | generated / Git紧凑产物 |

| [docs/disconnect_continue_prompt.md](disconnect_continue_prompt.md) | SSH断线后的单一执行接管指令 | 读取各checkout progress/run；完成既有实验、报告和集成，不重复启动 | active |
| [scripts/continue_disconnected.sh](../scripts/continue_disconnected.sh) | 远程tmux内运行接管Codex | 提示文件→NAS专属日志/final/exit code，不依赖本地SSH | active |
| /root/nas/spatialframe_tasks/disconnect_handoff_20261016/ | 断线续接运行日志与最终回复 | 上述脚本生成；实际Codex JSONL/错误/结果/退出码，不随Git | generated |
| [docs/tool_main_v1_report.md](tool_main_v1_report.md) | 查询修复三组主干对照中文交付 | 读取协议/raw/指标，说明收益、回退、成本、限制与复核 | active |
| [scripts/check_tool_main.py](../scripts/check_tool_main.py) | 独立复算工具主干成绩及页面验收 | raw/labels/metrics→independent_audit；可选browser-url→截图/浏览器检查 | active |
| [src/mirrorframe/query_repair_v3.py](../src/mirrorframe/query_repair_v3.py) | 实用查询转换与独立固定工具v3 | adapt(question)/AutomaticLocatorV3(image,question)；输出查询、警告、真实观察 | active |
| [src/mirrorframe/tool_main.py](../src/mirrorframe/tool_main.py) | 既有数据三组工具对照 | python -m mirrorframe.tool_main prepare/smoke/tools/infer/report；历史只读输入→本任务运行 | active |
| [src/mirrorframe/tool_main_report.py](../src/mirrorframe/tool_main_report.py) | 工具对照计分、源图bootstrap与逐题页 | 由tool_main report调用；raw+接受标签→metrics/HTML | active |
| [tests/test_query_repair_v3.py](../tests/test_query_repair_v3.py) | v3语义、隔离、回退及后端一致性测试 | unittest discovery；合成输入→断言 | active |
| artifacts/tool_main_v1/ | 本轮协议、640题查询、复用记录、工具及模型raw、指标和页面 | tool_main生成，query_change_summary由training_queries逐项统计并由check_tool_main核验；protocol/reuse/execution/report_audit索引；review_images与smoke_views留NAS可重建，review_images_manifest逐图绑定原图/观察及缩略图SHA | generated / Git紧凑产物 |
| artifacts/runs/*tool_main*/ | 独立工具/推理运行和源码快照 | tool_main tools/infer生成；实际视图、进程身份、日志、状态 | generated / NAS |
| [src/mirrorframe/query_repair_v2.py](../src/mirrorframe/query_repair_v2.py) | 独立保守查询转换与最小真实定位入口 | adapt(question)或AutomaticLocatorV2(image,question)；当前问题→状态/原因/旧转换/查询，真实模型入口复用旧后端；无gold/ID输入 | 当前；旧实现未改 |
| [tests/test_query_repair_v2.py](../tests/test_query_repair_v2.py) | 语义、隔离、旧行为与助手来源契约 | unittest discovery；合成输入/后端、旧源码及审查冻结SHA→9项检查 | 当前 |
| [scripts/audit_query_repair_v2.py](../scripts/audit_query_repair_v2.py) | 640训练查询CPU比较与冻结后关联 | --out新目录；冻结训练问题及助手记录→逐题变化、分类、关联、哈希manifest；不推理 | 当前 |
| [scripts/render_query_review_v2.py](../scripts/render_query_review_v2.py) | 40图原图/真实自动叠图并排材料 | --out新目录；旧盲查JSON+原图→8张PNG和SHA索引，不读gold、不产生审查证据 | 当前 |
| [scripts/prepare_query_repair_sources.py](../scripts/prepare_query_repair_sources.py) | 公开候选许可/下载/历史图像初筛 | --out新目录；9个Commons文件+历史图像→许可/作者/失败/哈希/近重复线索；不自动接受数据 | 当前 |
| [configs/query_repair_v2_protocol.json](../configs/query_repair_v2_protocol.json) | 实验2准备更新版与具体缺项 | 阅读；继承v1设计、40图授权、保守适配器及0/80库存→开跑条件 | 准备交付，执行未就绪 |
| [docs/query_repair_v2_report.md](query_repair_v2_report.md) | 40图助手结论、修复、CPU差异、新源库存与缺额 | 阅读；本轮紧凑记录→中文解释和复现命令，不作独立证据 | 当前报告 |
| [artifacts/query_repair_v2/](../artifacts/query_repair_v2/) | 本阶段助手审查、CPU比较、来源库存和验收记录 | first_pass人工编写的助手视觉记录先冻结；cpu由audit_query_repair_v2.py生成；sources由prepare_query_repair_sources.py生成并单存visual_triage；delivery绑定最终文件SHA | 当前紧凑产物，随Git；human_review=null |
| artifacts/tool_views/query_review_v2/ | 40图助手实际查看的8张并排图 | render_query_review_v2.py重建，SHA见viewed_sheets.json；只画真实自动观察 | 生成/可重建，Git忽略 |
| artifacts/runs/20261015T151255Z_pengxingchen-91_source_inventory/ | 4张真实下载公开候选原图 | 来源库存中的URL/远端SHA1/本地SHA256可重取；输入公开图片，输出缓存 | 生成/可下载，Git忽略，0接受 |
| [.gitignore](../.gitignore) | 本机缓存与私有/大型产物排除 | Git自动使用；模型/runs、SFT准备源码副本、tool-main视图及pipeline_1k复核图片不随push上传；复核图片实际哈希由review_visual_resources绑定 | 当前 |
| [scripts/audit_tool_opportunities.py](../scripts/audit_tool_opportunities.py) | 冻结训练记录的查询语义候选问题、工具机会与成本审计 | Conda运行 --out 新目录；640题输入／工具／教师／动作→哈希汇总、逐题记录、40图盲查材料；不推理或改旧标签 | 当前 |
| [scripts/check_query_opportunity_audit.py](../scripts/check_query_opportunity_audit.py) | 独立教师整数计数与实际Chromium盲查页验证 | --out新JSON；冻结raw／gold／manifest与8765页面→计数、40图解码、叠图和合成导出检查；不产生人工审核 | 当前 |
| [tests/test_query_opportunity_audit.py](../tests/test_query_opportunity_audit.py) | 审计覆盖、来源、raw一致性、四格统计及盲查信息隔离测试 | unittest；合成记录→拒绝错误与检查抽样确定性，不作科研证据 | 当前 |
| [configs/query_repair_v1_protocol.json](../configs/query_repair_v1_protocol.json) | 实验2最小查询修复与接口隔离设计 | 阅读；继承checkpoint／工具、80新源配额、9组与门槛→执行前需补数据／源码锁；不含运行结果 | 历史设计冻结，当前准备见v2 |
| [docs/query_opportunity_audit_v1_report.md](query_opportunity_audit_v1_report.md) | 第一阶段训练审计结果、盲查入口和证据边界 | 阅读；summary／queries／manifest→中文结果及待人工审查说明 | 当前报告 |
| [artifacts/query_opportunity_audit_v1/](../artifacts/query_opportunity_audit_v1/) | 查询审计紧凑产物和40图盲查材料 | audit_tool_opportunities.py生成；manifest绑定输入／输出，summary/queries为诊断，blind_review与sampling保留种子／待人工来源；verification及delivery检查单列 | 历史产物，随Git；本次诊断改用v2助手审查 |
| [AGENTS.md](../AGENTS.md) | 执行、文件说明、NAS单一写入方及GitHub恢复／交接规则 | 会话启动读取；按存储场景接管，一个阶段交付，完成或暂停均记录 | 当前 |
| [docs/trajectory_sft_v1_report.md](trajectory_sft_v1_report.md) | 两阶段最终中文结果、退化类别与案例、成本和后续边界 | 阅读；三检查点审计报告与真实功能／浏览器证据→汇总结论和在线入口 | 当前报告 |
| [README.md](../README.md) | 项目入口和两种跨服务器续接提示词导航 | 人工/Codex先接管，再按当前进度恢复环境和执行 | 当前 |
| [reports/导师汇报_20261014.md](../reports/导师汇报_20261014.md) | 导师汇报用图文进展、六组提示说明、结果、案例与下一步计划 | 阅读；截至2026-10-06的实验报告和真实输入图片→2026-10-14口语化汇报材料 | 汇报快照 |
| [reports/导师汇报_20261014.docx](../reports/导师汇报_20261014.docx) | 同名Markdown汇报的Word导出版，嵌入7图并保留5张表格 | Word打开／发送；Pandoc转换与python-docx排版，输入／输出SHA、版本和版式见assets/20261014/word_export.json | 生成的汇报文件，随Git保存 |
| [reports/assets/20261014/](../reports/assets/20261014/) | 汇报引用的7张实际输入图、来源manifest及Word导出记录 | 按manifest.json的source复制到file并校验sha256；原图／审核图／自动图／关键点／骨架→未修改的展示副本；word_export.json记录Word生成与核验 | 汇报素材，随Git保存 |
| [configs/annotation-tools-tested.txt](../configs/annotation-tools-tested.txt) | RTMLib标注工具依赖快照 | 仅重跑标注工具时用于隔离环境 | 当前 |
| [configs/conda-environment.yml](../configs/conda-environment.yml) | Python 3.10 Conda基础环境 | conda env create -f；输出spatialframe环境 | 当前 |
| [configs/fixed-tool-environment.txt](../configs/fixed-tool-environment.txt) | 当前真实工具CPU依赖版本 | Conda spatialframe内按记录安装，headless最后安装；完整实际版本见fixed_tool_v1协议 | 当前 |
| [configs/environment-tested.txt](../configs/environment-tested.txt) | 模型依赖版本快照（含处理器所需torchvision） | 先装CUDA PyTorch再pip -r；供环境复现 | 当前 |
| [configs/protocol_v1.json](../configs/protocol_v1.json) | 实验种子、预算与研究门槛 | 实验配置参考；当前诊断不等待未来门槛 | 当前 |
| [docs/annotation_protocol.md](../docs/annotation_protocol.md) | 独立标注与辅助审核规范 | 标注/审核及来源判断时使用 | 当前 |
| [docs/architecture.md](../docs/architecture.md) | 项目架构图 | 理解模块、数据流和Agent流程 | 当前 |
| [docs/archive/implementation_plan_through_20261003.md](../docs/archive/implementation_plan_through_20261003.md) | 原研究路线及调整记录 | 历史对照；现行计划在docs根目录 | 归档 |
| [docs/archive/implementation_plan_through_20261019.md](../docs/archive/implementation_plan_through_20261019.md) | 89d4b69时点的实施计划与独立裁剪建议；仅迁移相对链接 | 历史对照，不作为当前执行顺序；现行计划见docs根目录 | 归档 |
| [docs/archive/progress_through_20261003.md](../docs/archive/progress_through_20261003.md) | 完整旧进度台账 | 按需复查历史命令/失败，不作为当前待办 | 归档 |
| [docs/archive/reports/项目进展汇报_20260922.md](../docs/archive/reports/项目进展汇报_20260922.md) | 旧汇报与实验案例 | 历史阅读；配图在同目录assets | 归档 |
| [docs/experiment_protocol.md](../docs/experiment_protocol.md) | 防泄漏、比较和研究结论规则，含当前Agent/RL与历史协议适用范围 | 实验设计及评分时查阅，旧阶段门槛不覆盖当前范围 | 当前 |
| [docs/file_index.md](../docs/file_index.md) | 本索引；手写文件逐项与批量数据分组介绍 | 新增/移动/删除文件时同一提交维护 | 当前 |
| [docs/final_collection.md](../docs/final_collection.md) | 新来源独立盲测集的采集、双人审核与一次性终评签发办法 | P5 采集与保管人交接 | 当前 |
| [docs/implementation_plan.md](../docs/implementation_plan.md) | 两阶段路线：视觉辅助Agent/RL论文优先，身份绑定方法与机制后置 | 按1A→1B→1C→1D续接，读取核心对照、交付终点及第二阶段目标 | 当前 |
| [docs/visual_assistance_scaling_v1_design.md](../docs/visual_assistance_scaling_v1_design.md) | DepthLM借鉴、库存核查与第一阶段扩标/表示/密度/数据量实验设计 | 附件与历史证据→640对训练目标、六组训练、有限评价及Agent动作衔接；未运行 | 当前设计 |
| [docs/visual_assistance_prep_v1_review.md](../docs/visual_assistance_prep_v1_review.md) | 准备阶段独立复核与正式问题接通、92对评价、接收后训练计划 | 交付raw/manifest/代码→事实复算、入口错误定位和下一阶段验收；无新模型 | 当前复核与计划 |
| artifacts/visual_assistance_prep_v1_parent_review/ | 本轮只读父审查紧凑记录audit.json | 4401d61交付记录/哈希及CPU解析复核生成；保存实数、来源、检查范围与决策，不替代人审 | generated / Git |
| [docs/literature.md](../docs/literature.md) | 相关工作和创新边界 | 研究定位时查阅引用 | 当前 |
| [docs/next_stage_server_guide.md](../docs/next_stage_server_guide.md) | NAS／GitHub接管、固定模型迁移限制、资源策略与统一交接指南 | 先选存储场景；两种可复用提示词→继续一个已授权阶段、检查并同步 | 当前 |
| [docs/paired_diagnostic_v3_report.md](../docs/paired_diagnostic_v3_report.md) | 本轮真实四组诊断的中文解释、四个优先案例及复算/访问说明 | 人工核验入口；紧凑指标/原始预测/原图→结果解释与下一阶段建议 | 当前报告 |
| [src/mirrorframe/trajectory_comparison.py](../src/mirrorframe/trajectory_comparison.py) | 三检查点之间的严格逐题／配对／类别变化及成本对照 | python -m mirrorframe.trajectory_comparison；全部审计通过的dev和校准固定选择→comparison.json，不据dev另选模型／提示 | 当前，待policy/control完成 |
| [tests/test_trajectory_comparison.py](../tests/test_trajectory_comparison.py) | 跨检查点转移计数、完整配对与原始答案保护测试 | unittest；合成配对数据→验证比较逻辑，非实验结果 | 当前 |
| [src/mirrorframe/trajectory_report.py](../src/mirrorframe/trajectory_report.py) | 已完成轨迹评价的逐条输入／调度／成本核验与分类配对报告 | calibration或dev --variant；完整raw、真实工具和gold→不修改raw的紧凑包、类别／转移／bootstrap与成本指标 | 当前 |
| [scripts/check_trajectory_tools.py](../scripts/check_trajectory_tools.py) | 完整main train真实工具数据验收与紧凑归档 | 完整tools_execution、冻结输入／源码、真实调用与渲染→tools_verified目录；检查覆盖顺序、失败回退、几何、哈希与耗时，不认定语义正确 | 当前，640条完整验收通过 |
| [tests/test_trajectory_tool_audit.py](../tests/test_trajectory_tool_audit.py) | 工具证据被改写／失败处理／计费／几何门槛测试 | unittest；合成临时记录验证拒绝逻辑，不作为实验数据 | 当前 |
| [scripts/check_trajectory_results.py](../scripts/check_trajectory_results.py) | 独立JSON解析与整数／左右召回／配对转移／成本复算 | --variant --split；紧凑raw与gold→audit.json，不引用运行器或报告评分函数，不独立复算CI | 当前 |
| [tests/test_trajectory_report.py](../tests/test_trajectory_report.py) | 报告原始输出保护、输入篡改、失败成本与独立复算测试 | unittest；临时图像字节及合成轨迹仅作软件验证，非实验结果 | 当前 |
| [src/mirrorframe/trajectory_evaluation.py](../src/mirrorframe/trajectory_evaluation.py) | 三检查点四组的冻结校准／dev运行、原C0/ST复用及固定模式选择 | prepare/calibration/select/dev --variant initial/policy/control；53对备用train选择，200道dev仅评价；真实工具延迟重放并单报成本 | 当前 |
| [tests/test_trajectory_evaluation.py](../tests/test_trajectory_evaluation.py) | 固定选择类别召回门槛、平局和raw重解析测试 | unittest；合成指标和动作→拒绝dev式答案修复／虚假调用及超预算 | 当前 |
| [src/mirrorframe/trajectory_live.py](../src/mirrorframe/trajectory_live.py) | 独立当前题的真实按需工具运行接口，无历史缓存／gold输入 | --variant --image --question [--out新目录]；模型动作触发实际CPU定位器和叠图，直接回答不初始化工具；保存真实分轮记录／调用／加载与墙钟时间 | 当前，initial两条预声明真实集成已核验 |
| [tests/test_trajectory_live.py](../tests/test_trajectory_live.py) | 按需初始化、输入隔离、一次调用上限及显式不可用测试 | unittest；临时图像与注入假后端只测调度，不作实验结果 | 当前 |
| [src/mirrorframe/trajectory_policy.py](../src/mirrorframe/trajectory_policy.py) | 一次真实工具调用上限的学习决策执行及固定对照 | 评价器传入当前题和延迟工具提供器；输出原始分轮回答、动作与总生成／视觉／工具成本；不接收gold | 当前，真实动态评价未执行 |
| [src/mirrorframe/trajectory_training.py](../src/mirrorframe/trajectory_training.py) | 已有adapter上的轨迹SFT及同优化步数追加SFT对照 | prepare/verify/train --variant policy或control --smoke；完整main train工具与C0/ST raw→冻结监督集／协议、独立adapter；不支持resume | 当前，待采集完成后冻结并运行 |
| [tests/test_trajectory_policy.py](../tests/test_trajectory_policy.py) | 决策前不可读工具、失败计费、预算和固定对照测试 | unittest；脚本式合成回答仅测试调度，不构成实验预测 | 当前 |
| [tests/test_trajectory_training.py](../tests/test_trajectory_training.py) | 训练前完整性和覆盖率门槛测试 | unittest；临时raw与索引→拒绝running、改写、重复或额外ID | 当前 |
| [src/mirrorframe/trajectory_dialogue.py](../src/mirrorframe/trajectory_dialogue.py) | 学习动作的严格JSON、工具观察白名单和assistant-only多轮loss | 由后续训练／推理调用；当前题与真实观察→对话，train-only反事实→监督目标；PIL像素代替文件路径 | 当前，训练未执行 |
| [src/mirrorframe/trajectory_teacher.py](../src/mirrorframe/trajectory_teacher.py) | 主训练集C0／ST反事实回答采集 | python -m mirrorframe.trajectory_teacher prepare/C0/ST；已有SFT adapter和640题→独立完整raw run；ST需完整真实工具结果 | 当前 |
| [tests/test_trajectory_dialogue.py](../tests/test_trajectory_dialogue.py) | 动作标签来源、严格解析、工具失败和白名单测试 | unittest；合成train/dev／工具输出→防泄漏及严格动作验证 | 当前 |
| [scripts/publish_trajectory_review.py](../scripts/publish_trajectory_review.py) | 两阶段导航与三检查点200题在线只读核验页 | --out 新目录；全部已独立核验dev包→HTML、懒加载图片与仅展开才请求的raw JSON、发布manifest；未齐全不发布 | 当前 |
| [scripts/check_trajectory_review.py](../scripts/check_trajectory_review.py) | 真实Chromium检查在线轨迹页及按需加载 | --url --out；实际发布页→全部图像解码、各筛选、三检查点展开记录、前序页面链接与截图；不代表客户端SSH验收 | 当前 |
| [scripts/check_trajectory_training.py](../scripts/check_trajectory_training.py) | 监督集与真实SFT权重的独立训练验收 | --variant policy/control [--prepared-only或--smoke]；固定gold／teacher／监督集／步骤／adapter→目标顺序、token、真实参数更新核验与紧凑日志，权重不复制入Git | 当前 |
| [tests/test_trajectory_training_audit.py](../tests/test_trajectory_training_audit.py) | 训练核验对错误顺序、更新步、token与非有限loss的拒绝测试 | unittest；字符tokenizer仅作记账测试，真实token边界另由check_trajectory_mask验证 | 当前 |
| [scripts/check_trajectory_teacher.py](../scripts/check_trajectory_teacher.py) | 完整train teacher的独立raw／输入／源码快照核验和紧凑归档 | C0或ST；完整run→teacher组目录及verification.json，不调用模型或改答案 | 当前 |
| [scripts/check_trajectory_mask.py](../scripts/check_trajectory_mask.py) | 真实处理器的多轮loss掩码检查 | --out NEW_JSON；本地processor和合成工具消息→逐token监督、独立目标token边界与图像数量核验，含直接回答及完整状态，不运行模型 | 当前 |
| [src/mirrorframe/trajectory_tools.py](../src/mirrorframe/trajectory_tools.py) | 主训练集真实工具轨迹准备，防止校准／dev混入 | python -m mirrorframe.trajectory_tools prepare/run/verify；640道train图像和当前问题→冻结输入、真实CPU工具记录及叠图 | 当前 |
| [tests/test_trajectory_tools.py](../tests/test_trajectory_tools.py) | 轨迹准备划分与来源隔离测试 | unittest；合成污染输入→排除备用／dev并拒绝重复ID和跨集来源 | 当前 |
| [artifacts/trajectory_sft_v1/](../artifacts/trajectory_sft_v1/) | 第二阶段准备／teacher／评价协议、无答案输入、紧凑raw与执行／核验索引 | trajectory_tools生成；完整工具run及图片在NAS artifacts/runs，紧凑协议／索引随Git；tools_verified含完整640条真实工具raw与哈希／调用／输入验收；results_initial_dev含四组200题raw、指标与独立审计，live_initial_*含两条预声明真实调用／直接回答原始证据、启动身份与哈希核验；teacher_ST含640条完整回答及独立核验；training_protocol与train_policy/control冻结实际监督，supervision_*_audit记录独立训练前检查；training_*_smoke含两组真实训练冒烟步骤、成本、权重哈希与独立核验（权重仅NAS）；training_policy与training_control各含正式1280回合／160步训练记录、成本及独立权重核验；results_policy_calibration含424条校准raw、报告和独立审计，results_policy_dev含800条dev raw及全体／旧／新类别、题对、转移与成本独立审计，selection_policy冻结FIXED，live_policy_cases预声明按预测动作选择的无评分真实运行样例及缺失动作类别；results_control_calibration含424条对照校准raw和独立审计，results_control_dev含800条对照dev raw、全体／旧／新报告与独立评分审计，selection_control冻结ST，live_control_cases预声明真实调用／直接回答样例及未解析动作计数；comparison.json由trajectory_comparison生成，绑定三个已审计检查点及冻结选择，报告全部预定跨模型比较与分组区间／成本；live_trained_verification及live_policy_answer/live_control_locate/live_control_answer保存三条预声明真实功能检查和一致性核验（完整run及图片NAS）；review.html/online_review.json由publish_trajectory_review生成，浏览器结果及截图browser_verification.*验证在线页，2400份按需详情和图像链接在/tmp/spatialframe-online-review/trajectory由同脚本重建；delivery_tests.log保存交付前完整unittest结果；assistant_review.json保存四例助手视觉／raw检查与格式失败分类，completion_audit.json保存两阶段要求到证据的交付映射及哈希 | 已生成并核验；完整run/权重仅NAS |
| [docs/progress.md](../docs/progress.md) | 唯一当前交接摘要、资源依赖、产物位置与下一动作 | 会话先读顶部；阶段完成或中途暂停均更新，详细证据链接run | 当前 |
| [pyproject.toml](../pyproject.toml) | 包定义与依赖范围 | pip install -e .；生成可导入mirrorframe | 当前 |
| [scripts/annotation/build_packet.py](../scripts/annotation/build_packet.py) | 合并机器候选与助手复核 | python脚本--help；工具运行→待人工审核包 | 当前 |
| [scripts/annotation/check_browser.py](../scripts/annotation/check_browser.py) | 审核页浏览器交互验证 | --page URL --out JSON；隔离浏览器验证确认／保存／框点编辑／导出导入及全部图片，支持HTTP和离线页 | 当前 |
| [scripts/annotation/download_grounding.py](../scripts/annotation/download_grounding.py) | 固定版本DINO权重下载 | python脚本--help；输出独立模型目录 | 当前 |
| [scripts/annotation/render_review.py](../scripts/annotation/render_review.py) | 生成审核叠图联系表 | python脚本--help；审核包→图片，不新增证据 | 当前 |
| [scripts/annotation/run_grounding.py](../scripts/annotation/run_grounding.py) | Grounding DINO候选框 | python脚本--help；图像→真实候选/失败记录 | 当前 |
| [scripts/annotation/build_pose_adjudication.py](../scripts/annotation/build_pose_adjudication.py) | 两例身份冲突的离线人工裁定表生成器 | conda run -n spatialframe python脚本 --out NEW_DIR；既有审核数据、冲突记录和原图→内嵌图像HTML与manifest，支持框点编辑和浏览器JSON导出，不写回原数据 | 当前 |
| [scripts/annotation/check_pose_adjudication.py](../scripts/annotation/check_pose_adjudication.py) | 裁定表浏览器验收 | python脚本 --page HTML --out NEW_JSON；临时合成输入验证导出、未决冲突、坐标映射及确认失效；输出验收记录，不保存人工提交 | 当前 |
| [scripts/annotation/run_pose.py](../scripts/annotation/run_pose.py) | 真实姿态预标注 | 独立RTMLib环境运行--help；盲包→版本化工具运行 | 当前 |
| [scripts/check_diagnostic_review.py](../scripts/check_diagnostic_review.py) | Chromium检查只读诊断页、全部原图、筛选与叠图 | python脚本--url 页面 --out 新JSON；需可选playwright/Chromium，不修改标注 | 当前 |
| [scripts/check_readiness.py](../scripts/check_readiness.py) | 本机资源与已接收数据检查 | python scripts/check_readiness.py --help；stdout或新JSON报告 | 当前 |
| [scripts/download_model.py](../scripts/download_model.py) | 固定版本Hub下载入口（默认Qwen3.5-4B，其他repo须指定独立输出目录） | python scripts/download_model.py --help；输出模型/manifest | 当前 |
| [scripts/near_candidates.py](../scripts/near_candidates.py) | 近重复图片候选筛查 | python scripts/near_candidates.py --help；生成候选清单 | 当前 |
| [src/mirrorframe/__init__.py](../src/mirrorframe/__init__.py) | Python包入口 | 供import mirrorframe；无CLI | 当前 |
| [src/mirrorframe/agent.py](../src/mirrorframe/agent.py) | 类型化Agent和工具调用循环 | 由CLI调用；问题/图像→状态、观察和回答 | 当前 |
| [src/mirrorframe/annotation_ui.py](../src/mirrorframe/annotation_ui.py) | 原独立盲标页面生成 | 由CLI annotation-ui调用；盲包→HTML | 当前 |
| [src/mirrorframe/annotations.py](../src/mirrorframe/annotations.py) | 独立标注校验、裁决与配对 | 由CLI/assisted调用；标注→校验和问题对 | 当前 |
| [src/mirrorframe/assisted.py](../src/mirrorframe/assisted.py) | 辅助审核校验及配对导出 | python -m mirrorframe.assisted --help；机器包/审核→报告/派对 | 当前 |
| [src/mirrorframe/assisted_ui.py](../src/mirrorframe/assisted_ui.py) | 辅助审核页面生成 | 由assisted及扩充编译器调用；预填包＋原图→动态数量HTML，embed_images=True生成可离线自包含页 | 当前 |
| [src/mirrorframe/cli.py](../src/mirrorframe/cli.py) | 数据/旧推理/评分命令入口 | python -m mirrorframe.cli --help；旧infer需要options | 当前 |
| [src/mirrorframe/data.py](../src/mirrorframe/data.py) | 数据审计及分层试点抽样 | 由CLI audit/pilot调用；原数据→审计/试点 | 当前 |
| [src/mirrorframe/diagnostics.py](../src/mirrorframe/diagnostics.py) | 运行成本与证据指标汇总 | 由评分调用；真实记录→诊断统计 | 当前 |
| [src/mirrorframe/evaluate.py](../src/mirrorframe/evaluate.py) | 单题/配对评分与bootstrap | 由CLI调用；gold+预测→指标，不改变预测 | 当前 |
| [src/mirrorframe/geometry.py](../src/mirrorframe/geometry.py) | 框、IoU与画面关系计算 | 数据/工具/评分模块调用；坐标→几何结果 | 当前 |
| [src/mirrorframe/io.py](../src/mirrorframe/io.py) | JSON/JSONL、安全图像路径、SHA256 | 各模块调用；文件读写及校验 | 当前 |
| [src/mirrorframe/model.py](../src/mirrorframe/model.py) | 本地HF推理与语义提示 | 由CLI/Agent调用；图像+提示→原始输出/成本 | 当前 |
| [src/mirrorframe/model_download.py](../src/mirrorframe/model_download.py) | 按repo锁定revision、跨模型目录保护、缓存复用及下载状态 | 由download_model脚本调用；Hub→快照/manifest | 当前 |
| [src/mirrorframe/model_paths.py](../src/mirrorframe/model_paths.py) | 统一模型路径与下载完成筛查 | 由CLI/train/readiness调用；参数/环境→模型路径，支持含Qwen3.5-4B子目录的集合目录 | 当前 |
| [src/mirrorframe/provenance.py](../src/mirrorframe/provenance.py) | 源码、完整模型相关依赖及权重元数据快照 | 推理/训练运行调用；输出来源记录 | 当前 |
| [src/mirrorframe/readiness.py](../src/mirrorframe/readiness.py) | 区分历史完成和本机就绪 | 由check_readiness脚本调用；文件/GPU→检查报告 | 当前 |
| [src/mirrorframe/relations.py](../src/mirrorframe/relations.py) | 类型化关系推导 | 由Agent调用；状态→目标参考系关系 | 当前 |
| [src/mirrorframe/semantics.py](../src/mirrorframe/semantics.py) | 语义规范化与选项投影 | 推理/评分调用；语义/选项→规范答案 | 当前 |
| [src/mirrorframe/tools.py](../src/mirrorframe/tools.py) | 真实裁剪、定位接口、观察渲染 | 由Agent调用；图像/参数→工具观察 | 当前 |
| [src/mirrorframe/train.py](../src/mirrorframe/train.py) | LoRA语义/正式证据状态SFT | python -m mirrorframe.train --help；训练数据→新adapter运行 | 当前 |
| [tests/test_annotations.py](../tests/test_annotations.py) | 独立标注和页面测试 | python -m unittest discover -s tests -v；临时输入→断言 | 当前 |
| [tests/test_assisted.py](../tests/test_assisted.py) | 辅助审核来源和导出测试 | python -m unittest discover -s tests -v；临时输入→断言 | 当前 |
| [tests/test_core.py](../tests/test_core.py) | 核心语义、工具、评分与训练门槛测试 | python -m unittest discover -s tests -v；临时输入→断言 | 当前 |
| [tests/test_model_setup.py](../tests/test_model_setup.py) | 固定版本下载重试、跨模型目录拒绝及模型路径测试 | python -m unittest discover -s tests -v；临时输入→断言 | 当前 |
| [tests/test_readiness.py](../tests/test_readiness.py) | 迁移资源/数据状态测试 | python -m unittest discover -s tests -v；临时输入→断言 | 当前 |
| [src/mirrorframe/paired_diagnostic.py](../src/mirrorframe/paired_diagnostic.py) | v3冻结配对感知诊断，当前题选匿名锚点、防泄漏输入、smoke门槛及真实推理 | python -m mirrorframe.paired_diagnostic --help；已接收数据/模型→新完整runs | 当前 |
| [src/mirrorframe/paired_report.py](../src/mirrorframe/paired_report.py) | 四组原始输出重评分、聚类bootstrap、中文报告及只读叠图核验页 | python -m mirrorframe.paired_report --runs A B C D --out 新目录；gold和完整runs→紧凑核验包 | 当前 |
| [tests/test_paired_diagnostic.py](../tests/test_paired_diagnostic.py) | 防泄漏、当前题锚点、配对/划分、异常评分与页面资源测试 | unittest discovery；实际结构与临时合成输出→断言，无模型 | 当前 |

| [src/mirrorframe/overlay_diagnostic.py](../src/mirrorframe/overlay_diagnostic.py) | 冻结九组提示／数值／真实栅格叠图开发对照；确定性几何渲染、防泄漏输入、空闲GPU等待、smoke门槛及真实推理 | python -m mirrorframe.overlay_diagnostic prepare/verify/run/rebuild-views；已接收数据、原图和模型→协议、输入清单、叠图与完整runs | 当前 |
| [tests/test_overlay_diagnostic.py](../tests/test_overlay_diagnostic.py) | 叠图坐标、像素保留、配对共图、无标签泄漏和公平提示对照检查 | unittest discovery；合成图像及已接收题结构→断言，无GPU | 当前 |

| [src/mirrorframe/overlay_report.py](../src/mirrorframe/overlay_report.py) | 九组实际输入验证、严格重评分、独立事后围栏内容检查、单题/配对转移及实际PNG核验页 | python -m mirrorframe.overlay_report --run RUN --out NEW；完整实际run→紧凑预测、指标、审计、报告、HTML | 当前 |
| [scripts/check_overlay_diagnostic.py](../scripts/check_overlay_diagnostic.py) | 验证真实HF预处理张量、全dev公平token预算、指标复算、Chromium全部输入图片及实际CJK字体 | python脚本 inputs/results/browser/formats；协议或完成产物→新验证JSON | 当前 |
| [tests/test_overlay_report.py](../tests/test_overlay_report.py) | 检查单题/配对效应、CPU来源、错误输入拒绝及事后围栏分析不放宽主解析 | unittest discovery；临时合成输出→断言 | 当前 |
| [docs/overlay_diagnostic_v1_report.md](overlay_diagnostic_v1_report.md) | 九组提示与视觉叠图对照方法、结果状态、复算和迁移命令 | 阅读并交叉核查冻结协议/原始输出；报告全部九组实际结果、区间、案例和适用边界 | 当前 |

| [src/mirrorframe/overlay_cpu.py](../src/mirrorframe/overlay_cpu.py) | 同冻结九组输入、同权重/bfloat16/预算的独立CPU备用完整对照 | python -m mirrorframe.overlay_cpu；cpu_protocol与原协议→独立CPU运行及execution_cpu；不与GPU混合预测 | 当前 |

| [src/mirrorframe/adjudication.py](../src/mirrorframe/adjudication.py) | 来源绑定的纯标签裁定接收及历史输出重评分 | python -m mirrorframe.adjudication --submission JSON --out NEW_DATA --results NEW_RESULTS；人工导出与v1→v2数据和指标，输入变化拒绝沿用旧预测 | 当前 |
| [src/mirrorframe/fixed_tools.py](../src/mirrorframe/fixed_tools.py) | 真实DINO人物/目标定位及RTMW匿名锚点 | fixed_tool_diagnostic调用AutomaticLocator(PIL图像,当前问题)；固定词表/阈值→实际候选、置信度、失败与耗时，不读取审核几何 | 当前 |
| [src/mirrorframe/fixed_tool_diagnostic.py](../src/mirrorframe/fixed_tool_diagnostic.py) | 六组真实工具固定流程开发对照 | python -m mirrorframe.fixed_tool_diagnostic preflight/prepare/verify/run；v2、固定模型→训练预检、冻结协议、无答案输入、新run及逐题失败回退 | 当前 |
| [src/mirrorframe/fixed_tool_report.py](../src/mirrorframe/fixed_tool_report.py) | 完整固定工具run来源核验、严格重评分、转移／配对区间、screen计算器、覆盖和成本、实际输入页面 | python -m mirrorframe.fixed_tool_report --run RUN --out NEW；完整run与v2标签→紧凑报告，不修改冻结推理 | 当前 |
| [scripts/check_fixed_tool.py](../scripts/check_fixed_tool.py) | 独立整数计数、紧凑记录哈希与真实浏览器验收 | python脚本 results/browser；完成结果→results_verification或browser_verification，不覆盖旧检查 | 当前 |
| [tests/test_fixed_tools.py](../tests/test_fixed_tools.py) | 人工裁定来源拒绝、输入隔离、候选歧义及失败计数测试 | unittest discovery；合成候选及已接收导出→断言，无真实GPU | 当前 |
| [src/mirrorframe/pose_diagnostic.py](../src/mirrorframe/pose_diagnostic.py) | 11组关键点密度、连线、身份oracle与图像数值融合固定对照 | python -m mirrorframe.pose_diagnostic prepare/verify/run/rebuild-views；审核数据和模型→冻结协议、实际PNG与完整run | 当前 |
| [src/mirrorframe/pose_cpu.py](../src/mirrorframe/pose_cpu.py) | 16线程CPU独立备用运行，冻结相同11组输入及模型参数 | python -m mirrorframe.pose_cpu；cpu_protocol和主协议→独立完整或保留部分run，不混合GPU结果 | 当前 |
| [src/mirrorframe/pose_report.py](../src/mirrorframe/pose_report.py) | 输入/源码核验、严格重评分、单题配对转移、格式敏感性与实际图像核验页 | python -m mirrorframe.pose_report --run RUN --out NEW；完整run和独立读取gold→紧凑输出、指标、报告、HTML | 当前 |
| [scripts/review_pose_results.py](../scripts/review_pose_results.py) | 已完成姿态结果的原始计数、screen坐标一致性、命名端点冲突和格式／内容变化核查 | conda run -n spatialframe python脚本 --out NEW_DIR；既有数据/紧凑raw→audit和32源图只读复核页，不改标签或主评分 | 当前 |
| [scripts/check_pose_diagnostic.py](../scripts/check_pose_diagnostic.py) | 实际预处理张量、旧基线输入复现、指标复算与浏览器图像核验 | python脚本 inputs/results/browser；冻结输入或真实结果→核验JSON | 当前 |
| [tests/test_pose_diagnostic.py](../tests/test_pose_diagnostic.py) | 无身份条件交换左右名称不变、防答案泄漏、缺失点、成对共图和相同提示测试 | unittest discovery；测试图与已接收数据→断言 | 当前 |
| [tests/test_pose_report.py](../tests/test_pose_report.py) | 严格格式失败保留、敏感性分析不改raw、身份oracle分开排名与配对退化测试 | unittest discovery；合成输出→断言，不计为模型结果 | 当前 |
| [docs/expansion_v1_report.md](expansion_v1_report.md) | 440条人工接收、320/80配额、抽检规则与新增dev评价 | 阅读manifest／协议／真实执行和结果，不把数据增加当模型收益 | 当前 |
| [docs/fixed_tool_v1_report.md](fixed_tool_v1_report.md) | v2人工裁定与真实自动工具六组诊断解释、成本失败和交接 | 阅读并核对冻结协议／紧凑原始输出；辅助来源开发结果，不作独立final | 当前 |
| [docs/pose_diagnostic_v1_report.md](pose_diagnostic_v1_report.md) | 当前关键点与骨架实验状态、实际结果和解释 | 阅读并核对协议与原始记录；不将身份oracle当自动工具收益 | 当前 |

| [src/mirrorframe/expansion.py](../src/mirrorframe/expansion.py) | 固定开发扩充抽样、全源图核验及近重复候选隔离 | python -m mirrorframe.expansion prepare --out NEW；旧manifest／原图／v2 IDs→无答案440候选、补充队列、指纹和协议，不变更原划分 | 当前 |
| [scripts/annotation/preannotate_expansion.py](../scripts/annotation/preannotate_expansion.py) | 新候选真实DINO检测和RTMW关节预标注 | conda run -n spatialframe python脚本 --packet BLIND --out NEW_RUN；像素和当前题部位类别→候选框／关節／置信度，不读取旧答案；单空闲GPU＋CPU姿态 | 当前 |
| [scripts/annotation/supervise_expansion.py](../scripts/annotation/supervise_expansion.py) | 真实候选图板与逐项助手决定编译器，绑定序号和sample_id并检查关节名 | python脚本 sheets/packet --run RUN；盲候选＋实际pose＋全量visual_review→图板或pending审核包／页面，禁止缺失助手记录时生成全包 | 当前 |
| [scripts/annotation/supplement_expansion_pose.py](../scripts/annotation/supplement_expansion_pose.py) | 漏检人物的真实RTMW姿态补充 | --base-run RUN --out NEW_RUN；盲图像＋助手ROI→追加真实pose、原始置信度、图板和来源哈希；CPU4线程，不覆写原预测 | 当前 |
| [src/mirrorframe/expansion_accept.py](../src/mirrorframe/expansion_accept.py) | 本批440条人工提交校验及320/80冻结配额合并 | python -m mirrorframe.expansion_accept --submission JSONL；冻结packet／v2／审核→v3主集、备用、新增dev及来源审计 | 当前 |
| [src/mirrorframe/annotation_sampling.py](../src/mirrorframe/annotation_sampling.py) | 后续扩充每20条随机抽1条及错误组升级复查 | 标注工作流调用make_plan/disposition；冻结ID／实际检查→组状态与独立的人类检查标记，不伪造未检查记录 | 当前 |
| [src/mirrorframe/expansion_diagnostic.py](../src/mirrorframe/expansion_diagnostic.py) | 新增48对dev六组固定流程评价 | python -m mirrorframe.expansion_diagnostic preflight/prepare/verify/run；v3新增dev及旧训练smoke→独立冻结协议和真实工具／单卡回答记录，旧源码不变 | 当前 |
| [src/mirrorframe/expansion_report.py](../src/mirrorframe/expansion_report.py) | 新增及合并dev真实结果核验和报告 | python -m mirrorframe.expansion_report --run RUN --out NEW；完整新增run＋旧结果哈希→新增48／合并80对指标、成本、转移、只读页面，禁止未完成run出报告 | 当前 |
| [scripts/publish_expansion_review.py](../scripts/publish_expansion_review.py) | 通过既有8766服务发布已核验只读结果 | --out 临时目录；验证后的review.html及引用图片→轻量HTML／仅所需图片链接及online_review哈希清单，沿用SSH转发 | 当前 |
| [scripts/check_expansion_eval.py](../scripts/check_expansion_eval.py) | 扩充评价整数计数、重评分及浏览器验收 | python脚本 results/browser；紧凑结果→独立计数和合并复算／96题288图解码与筛选验证 | 当前 |
| [tests/test_expansion_accept.py](../tests/test_expansion_accept.py) | 配额与抽检来源验证 | unittest discovery；合成对／抽检→冻结rank、旧记录保留、尾组、错误扩查、不伪造人工记录、同提示输入隔离与动态计分断言 | 当前 |
| [tests/test_expansion.py](../tests/test_expansion.py) | 扩充抽样排除、来源去重、固定配额／备用及镜像指纹验证 | unittest discovery；合成manifest／图像→抽样与审核绑定、离线原像素嵌入断言，无模型 | 当前 |

## 批量数据、生成产物与本机文件

| 路径 | 作用、生成方式与使用方法 | 状态／同步方式 |
|---|---|---|
| `data/mirrorqa_dedup_v1/` | 原图、原始VQA划分、去重记录；训练/审计读取，不改写 | 原始数据，Git保留 |
| `idea/` | 原始构想文件；历史设计参考，不修改 | 原始材料，Git保留 |
| `data/pilot_v1/` | selection、盲包、gold_private和抽样元数据；由data.make_pilot生成；gold只供训练/评分 | 当前试点，Git保留 |
| `data/annotations/assisted_pilot_v1/` | 待审核包、摘要、助手visual_review/overrides；build_packet生成；submissions子目录另见下行 | 当前预标注来源，Git保留 |
| `data/annotations/assisted_reviewed_v1/` | manifest哈希、review_report校验、pairs问题对及排除报告；assisted校验/导出生成 | 当前已接收开发标签，Git保留 |
| `data/annotations/**/submissions/` | 原始人工提交；仅完整复验时需要，不能用机器结果代替 | 私有本机归档，Git忽略 |
| `data/manifests/new_sources.template.csv` | 新源采集登记模板，列定义本身为格式说明 | 未来采集入口，Git保留 |
| `data/final_private/` | 未来独立final；当前开发不读取 | 私有，Git忽略 |
| `data/annotations/expansion_v1/` | expansion生成selection、blind_packet、reserve_queue、image_fingerprints、near_candidates及protocol/status；360 train＋80 dev候选；visual_review记录逐图助手检查，packet须在全量记录后生成；等待用户审核，不是已接受标签 | 当前440条pending审核包，紧凑记录Git保留，原始人工提交仅NAS |
| `artifacts/expansion_v1/` | 新批次工具预检／执行索引、tool_predictions真实预测及tool_revision_audit版本差异，visual_checkpoint结构检查及tests检查点日志、后续审核交接与检查记录；v1/v2保留，当前无后缀记录指向v3；roi_*记录真实补充与派生预测、portable_review记录离线页哈希，browser_verification记录交互验收；完整run留在runs；生成器为preannotate_expansion／supplement_expansion_pose／supervise_expansion | 当前未完成扩充阶段，紧凑证据Git保留 |
| `data/annotations/assisted_reviewed_v2/` | adjudication生成pairs、manifest和accepted_adjudication；001将两例body答案left改right，几何不变，原v1完整保留 | 当前标签版本；Git保留，原始导出另存忽略的submissions |
| `artifacts/pose_rescore_v2/` | adjudication从v2标签与11组原始输出复算metrics及rescore_index；不重新推理，不覆盖v1指标 | 当前重评分；Git保留 |
| `artifacts/fixed_tool_v1/` | fixed_tool_diagnostic生成train_preflight、protocol、inputs与execution；fixed_tool_report生成results内紧凑真实输出、tools、指标、审计、报告与review页面；check_fixed_tool生成计数和浏览器核验；交付测试和manifest记录来源与校验和。完整run在忽略的runs，派生PNG在tool_views | 当前阶段，协议／紧凑证据Git保留，权重和完整run仅NAS／本机 |
| `artifacts/pose_adjudication_v1/` | build_pose_adjudication从两例冲突与原图生成自包含index.html和manifest；check_pose_adjudication生成browser_verification，tests.log为交付全套测试。人工裁定由浏览器下载或复制交回，不自动写入本目录或原始数据 | 已完成裁定入口；HTML可离线使用，Git保留；提交已接收至v2 |
| `artifacts/pose_review_v1/` | review_pose_results生成audit.json与review.html；visual_review.json记录助手查看全部32张源图和I叠图的非独立观察，browser_verification/tests记录验收，manifest记录哈希和交接；输入为pose_diagnostic_v1与已接收数据，输出复核证据、不产生新gold。截图位于忽略的artifacts/tool_views/pose_review_v1，由Playwright按sample_id排序、每页4例A/I实际图像渲染 | 当前复核，Git保留紧凑记录；截图仅NAS，可从原图／叠图重新渲染 |
| `artifacts/pose_diagnostic_v1/` | pose_diagnostic生成11组protocol、inputs、execution；PNG由rebuild-views按哈希重建。pose_report生成results原始紧凑输出、metrics、audit、run_index、中文报告及review；check_pose_diagnostic生成inputs/results/browser_verification；cpu_protocol与execution_cpu登记独立CPU备用及先完成整套选择规则；pause_handoff保存用户暂停状态、两run来源/哈希和31条CPU部分smoke原始输出，未完成dev；continuation_handoff记录本次NAS接管、运行身份、检查与助手视觉核查；delivery_tests.log保存本次56项测试；测试记录与最终artifact_manifest随交付保留 | 已完成开发对照，紧凑产物Git保留；PNG/完整runs仅NAS／本机 |
| `artifacts/overlay_diagnostic_v1/` | overlay_diagnostic生成九组冻结protocol、inputs哈希清单、execution实际状态；派生PNG存于tool_views并可通过rebuild-views按哈希重建。overlay_report生成results紧凑预测、metrics、audit、run_index、report_zh和review；check_overlay_diagnostic生成inputs/results/browser_verification及不改主指标的事后formats_verification；cpu_protocol冻结备用后端和按整套完成时间选择结果的规则，execution_cpu记录真实CPU运行；cpu_feasibility保存单条训练smoke的CPU资源可行性探测摘要，完整probe源码/日志在runs目录，非dev结果。selection及cpu_partial_index记录完整GPU先完成后停止CPU的实际选择/部分记录；browser_font_setup记录用户级CJK字体来源，before_font/initial检查为补强前记录，artifact_manifest为交付哈希。输出使用既有辅助标签，evidence_verified=false | 已完成开发对照，紧凑产物Git保留 |
| `artifacts/paired_diagnostic_v3/` | v3冻结protocol、artifact_manifest交付哈希清单、smoke/execution索引、tests日志；paired_diagnostic真实运行、paired_report生成results内紧凑预测/指标/错误分析/报告/HTML。coordinate_audit按中文报告的x坐标公式生成；verification逐项复算原始输出，browser_verification由check_diagnostic_review生成；run_index为来源manifest | 当前开发诊断，紧凑产物Git保留 |
| `artifacts/paired_diagnostic_v2/` | v2冻结protocol与失败smoke保留；data_validation/processor_check为数据/预处理检查，environment/browser_environment为实际依赖，model_manifest/readiness为下载脚本/就绪检查输出，download_transport记录官方SHA核验；v3沿用这些资源，evidence_verified=false | 本轮资源与失败证据，Git保留 |
| `artifacts/audit/` | 原数据审计manifest/摘要、近重复候选；data.audit及near_candidates生成 | 历史审计证据，Git保留 |
| `artifacts/annotation/` | 原盲标HTML；annotation_ui生成；保持原相对路径 | 保留入口，Git保留 |
| `data/annotations/assisted_reviewed_v3/` | expansion_accept生成400对主集、73对备用、381对有效新增、440条接受审核、48对新增dev＋训练smoke、审计与manifest | 当前机器辅助人工审核数据，Git保留；原件在submissions忽略目录 |
| `artifacts/expansion_eval_v1/` | expansion_diagnostic生成冻结协议／输入／execution；expansion_report生成results中的新raw、指标、旧批复用索引及只读HTML，check_expansion_eval生成复算／浏览器验收；completion、artifact_manifest记录完成身份及哈希，tool_repeatability记录跨运行一致性，case_audit为助手案例诊断，online_review／online_browser_verification由发布工具与浏览器生成；根目录tool_records、run_config/status、execution.log及resource_handoff为旧GPU超时尝试，completed_execution.log为当前成功日志；完整run在runs，PNG在tool_views | 当前扩充评价，紧凑证据Git保留 |
| `artifacts/annotation_expansion_v1/` | supervise_expansion调用assisted_ui生成440张审核HTML；packet及原图→仓库相对图片页面。离线内嵌版本在/root/nas/temp/expansion_review_20261005，由build_ui(embed_images=True)重建，身份见artifacts/expansion_v1/portable_review.json | 当前待人工审核；仓库HTML随Git，离线大文件仅NAS |
| `artifacts/annotation_assisted_v1/` | 辅助审核HTML和浏览器验证摘要；assisted_ui/check_browser生成 | 当前审核入口，Git保留 |
| `artifacts/environment.json`、`verification.json`、`readiness.json` | 旧环境/测试/就绪快照；复查历史，不代表当前机器 | 历史证据，Git保留 |
| `artifacts/runs/`、`artifacts/tool_views/` | 推理/训练/工具的完整真实运行记录与视图；新ID保存，不覆盖 | 本机保存、必要时单独迁移，Git忽略 |
| `artifacts/model_cache/` | 自动下载模型、Hub缓存和.spatialframe-download.json状态清单 | 可重下载；Git忽略 |
| `docs/archive/reports/assets/` | 旧汇报引用的两张实验图片，随汇报一起归档 | 历史证据，Git保留 |
| `temp/` | 用户原始备份及截图；不自动删除 | 本机保存，Git忽略 |
| `.venv/`、`.venv-annotation/`、Conda环境 | Python运行环境；不复制旧环境到新服务器 | 本机重建，Git不管理 |
| `__pycache__/`、`*.pyc`、`*.egg-info/`、`build/` | Python或打包自动生成；必要时可重建；不删除在用环境 | 缓存，Git忽略 |

严格JSON/JSONL/CSV和二进制文件不加入注释行；说明维护在本表、manifest或生成器文件头。新增批次在本表登记目录和来源，不逐条列出记录。

## 辅助标签SFT阶段（2026-10-14）

|路径|用途及使用／输入输出|状态|
|---|---|---|
|[src/mirrorframe/assisted_sft.py](../src/mirrorframe/assisted_sft.py)|独立辅助标签多任务训练；python -m mirrorframe.assisted_sft prepare/verify/train，v3和旧评价输入→冻结协议／train-only监督／单卡LoRA run|当前，辅助SFT对照已交付|
|[tests/test_assisted_sft.py](../tests/test_assisted_sft.py)|unittest检查来源、split、监督分离、确认快照、膝点识别及正式trainer门槛|当前|
|[docs/assisted_sft_v1_report.md](assisted_sft_v1_report.md)|本阶段方案、命令、归因限制及结果说明；配合progress读取|当前|
|`artifacts/assisted_sft_v1/`|assisted_sft生成protocol、train.jsonl、eval_inputs及execution；prepare snapshot仅NAS，源码原件和运行哈希用于复验；training_live_audit／smoke_verification记录运行核验，training/保留最终训练配置、日志与权重索引，training_verification核验完整覆盖及权重；results为前后raw／指标／网页，analysis为类别偏置和成本，case_audit为助手视觉诊断，browser_verification／online_review为发布验收，completion记录终态；紧凑记录随Git|当前，生成|
|`artifacts/tool_views/assisted_sft_v1/`|assisted_sft.prepare从train原图与审核几何生成PNG，可重建；不随Git|当前，生成|
|`artifacts/runs/20261014_assisted_sft_prepare_partial_pengxingchen-91/`|首次膝盖识别失败的日志、部分配置和PNG；无训练输出，不混入成功run|归档，仅NAS|
|[src/mirrorframe/assisted_sft_eval.py](../src/mirrorframe/assisted_sft_eval.py)|python -m mirrorframe.assisted_sft_eval run/report --run RUN；最终adapter与固定输入→480条预测、前后指标及复用哈希|当前|
|[tests/test_assisted_sft_eval.py](../tests/test_assisted_sft_eval.py)|unittest以临时adapter检查拒绝smoke、不完整训练、协议更换及权重篡改|当前|
|[scripts/check_assisted_sft.py](../scripts/check_assisted_sft.py)|python scripts/check_assisted_sft.py training --run RUN 或 results；冻结顺序／实际loss／adapter与raw→独立整数、配对、转移及训练校验记录|当前|
|[scripts/publish_assisted_sft_review.py](../scripts/publish_assisted_sft_review.py)|完成独立结果核验后，raw／固定图像→只读前后对照HTML和专用图片链接；默认发布至8766服务根目录sft子目录|当前|
|[scripts/analyze_assisted_sft.py](../scripts/analyze_assisted_sft.py)|核验raw与dev标签→类别混淆矩阵、平均召回、格式敏感性、回退与历史工具成本分析；不改主评分|当前|
|[tests/test_assisted_sft_analysis.py](../tests/test_assisted_sft_analysis.py)|unittest验证多数类别常量答案和无效输出下的类别平均召回计算|当前|

## 输入校准与连续两阶段任务

|路径|用途及输入输出／使用|状态|
|---|---|---|
|[src/mirrorframe/input_variants.py](../src/mirrorframe/input_variants.py)|input_search调用；当前题与声明观察→14候选请求、匿名叠图／上下文裁剪和严格解析，不读取答案或身体身份|当前|
|[src/mirrorframe/input_search.py](../src/mirrorframe/input_search.py)|python -m mirrorframe.input_search prepare/tools/calibration/select/dev；main/reserve、最终adapter及真实工具→冻结输入、不可变运行及受逐类召回门槛约束的选择|当前|
|[tests/test_input_search.py](../tests/test_input_search.py)|unittest验证输入隔离、真实工具失败回退、裁剪、状态schema和类别退化门槛|当前|
|[docs/input_search_v1_report.md](input_search_v1_report.md)|第一阶段方法、命令、范围和结果；与progress配合阅读|当前|
|`artifacts/input_search_v1/`|input_search生成protocol、无答案inputs、工具／校准／dev运行索引与selection、calibration_results/dev_results及独立verification；另含dev_audit／dev_visual_review完整dev核查和实际案例、online_review／browser_verification／截图在线验收、artifact_manifest资源与哈希清单、baseline_repeatability旧dev同输入基线复现、calibration_audit完整校准源码／回退／选择核查、tools完整紧凑工具raw／配置／日志、tools_verification覆盖和图像核验、visual_review助手实际图像诊断、tool_repeatability暂停前后记录的复现比较、pause_handoff暂停身份／SHA和paused_tools部分raw／配置／日志；记录有限搜索和备用数据用途，不重写人工标注|当前，生成|
|`artifacts/tool_views/input_search_v1/`|input_variants.render_views从原图与声明审核几何生成叠图／人物上下文crop；PNG可重建，仅NAS|当前，生成|
|[src/mirrorframe/input_search_report.py](../src/mirrorframe/input_search_report.py)|python -m mirrorframe.input_search_report calibration/dev；核对完整raw与输入／源码哈希，按schema在内存投影评分，输出分开校准／旧dev／新dev指标，原始文件不改；逐条件记录实际答案耗时和全部工具尝试成本（含失败／历史复用），附逐题目标／人物框的辅助审核一致性诊断|当前|
|[tests/test_input_search_report.py](../tests/test_input_search_report.py)|unittest检查状态不修正声明答案、raw不变、错误schema不挽救及缓存篡改拒绝|当前|
|[scripts/check_input_search.py](../scripts/check_input_search.py)|python scripts/check_input_search.py calibration/dev；compact raw→独立整数、左右召回、转移、同图视觉token、组件成本及选择复算记录|当前|

|[scripts/publish_input_search_review.py](../scripts/publish_input_search_review.py)|python scripts/publish_input_search_review.py --out NEW_DIRECTORY；冻结选择、已核验dev raw和图像→只读逐题在线对照、延迟加载图片链接及哈希manifest；供8766审核服务使用|当前|

### 2026-10-16 身份监督主干消融（独立任务）

- `src/mirrorframe/identity_ablation.py`：active；`python -m mirrorframe.identity_ablation prepare|verify|train|evaluate`；接收的main/reserve、只读原图和基础权重→冻结A/G/I监督、独立LoRA和BASE/A/G/I原图预测。
- `src/mirrorframe/identity_ablation_report.py`：active；同名模块入口；完整训练/预测raw与gold→复算指标、逐题HTML与产物哈希。
- `tests/test_identity_ablation.py`：active；unittest；接收训练fixture→字段增量、提示隔离、任务等价和来源划分检查。
- `artifacts/identity_ablation_v1/`：generated/active；由上述模块生成；协议、train/eval输入、紧凑记录、报告与核验页随Git；`preparation/`源快照和完整`artifacts/runs/`权重保留任务NAS，不进入普通Git。
- `scripts/run_identity_ablation.py`：active；成功I smoke后顺序独立运行A/G/I训练和BASE/A/G/I评价；输入冻结协议，输出每阶段log与sequence状态；失败不阻断无依赖组。

- `docs/identity_ablation_v1_report.md`：active；阅读入口；完整raw/指标/审计→中文结论、类别偏置与成本解释、NAS/Git交接。
- `artifacts/identity_ablation_v1/results/`：generated/active；identity_ablation_report生成，独立审计和Chromium核验补充；1224条raw、3840条训练steps、指标/run索引/报告、自含缩略图页面与验收记录随Git；权重和完整run仅任务NAS。

## 2026-10-16 两主干集成交付

|路径|用途、使用及输入输出|状态|
|---|---|---|
|[docs/parallel_main_v1_report.md](parallel_main_v1_report.md)|两份完整报告/冻结raw→中文综合结论、偏置与重复监督限制、唯一后续建议；不启动实验|active|
|[scripts/check_parallel_main.py](../scripts/check_parallel_main.py)|--tool-root PATH --identity-root PATH --out NEW_JSON；读取两任务gold/raw/协议及NAS权重，独立严格解析与整数/转移/训练身份核验，不加载模型|active|
|[scripts/check_parallel_review.py](../scripts/check_parallel_review.py)|--url http://127.0.0.1:8772 --out NEW_JSON；统一静态入口和两份指标→Chromium图像/过滤/raw展开检查及截图|active|
|artifacts/parallel_main_v1/|本次集成生成；手写index.html统一链接两页，check_parallel_main/check_parallel_review生成审计及浏览器记录，thumbnail_copy记录冻结复制，supervision_distribution由冻结train_I逐条统计；delivery索引最终测试/源码/产物SHA；紧凑产物随Git|generated/active|


## 匹配监督集成独立核验（2026-10-16）

- `scripts/check_identity_match.py`：active，独立核验两组训练目标、输入、12个预定子集、实际GPU/源码快照、更新及raw，逐项核对侧别召回、预测分布、题目/配对纠错致错及source-group配对bootstrap区间；`--root CHECKOUT --out NEW_JSON`运行，`--prepared-only`仅审查准备状态，输出不可冒充完整实验完成。
- `tests/test_identity_match_audit.py`：active，unittest；合成反例检验组提示泄漏、重复slot、错误辅助值和新增目标字段会被独立审计拒绝，不构成实验数据。
- `artifacts/identity_match_integration_v1/`：generated/active，`check_identity_match.py`生成准备/最终独立审计，git_recovery记录仅本新clone的对象库恢复；后续交付清单索引测试、页面与报告，不包含模型权重。

- `scripts/check_identity_match_review.py`：active，集成后执行`--url http://127.0.0.1:PORT --out NEW_JSON`；读取两任务页面和实际指标，Chromium核验506图卡/图像、相同相反与改善退化组合筛选、raw展开，输出浏览器记录及截图，不启动模型。

- `artifacts/identity_match_integration_v1/index.html`：active，手写统一浏览入口；链接两任务生成的逐题页，准备期明确标记主实验未完成，最终交付以实际结果更新状态。

- `docs/identity_match_integration_v1_report.md`：active，阅读入口；匹配实验真实raw/独立审计及CPU诊断→中文综合结果、证据边界与唯一后续实验建议，本轮不启动新实验。

## Identity matching v1 (active)

- `src/mirrorframe/identity_match.py`: versioned train/eval library and module CLI; accepted labels/base weights to frozen M_ID/M_REP inputs, full chat matching checks, independent LoRA runs and raw predictions.
- `src/mirrorframe/identity_match_report.py`: module CLI auditing completed matching runs and producing metrics, source-group intervals and static review page.
- `scripts/run_identity_match.py`: sequential smoke/train/evaluate launcher; frozen protocol to persistent per-stage logs, PIDs and exit status.
- `tests/test_identity_match.py`: CPU supervision isolation, accepted split and invalid group checks; run with unittest discovery.
- `artifacts/identity_match_v1/`: generated protocol, frozen train/eval/subset inputs, template token checks, stage indexes, compact reports/raw and self-contained review; generated by matching modules. Full runs/adapters remain under ignored `artifacts/runs/`; preparation snapshot stays on NAS.

- `docs/identity_match_v1_report.md`: active中文匹配监督交付报告；读取冻结协议、完整训练与612条真实raw，解释整数结果、成本、失败历史、边界和NAS权重交接；与生成results/report.md交叉核验。

- `artifacts/identity_match_integration_v1/`最终交付补充：独立审计与两组训练审计、browser.json/png、tests_delivery.log、review_service.json、delivery.json随Git；运行中HTTP访问日志review_service.log为本机忽略的可再生服务日志，非实验raw。

## 2026-10-17双参照系集成审查

- `artifacts/frame_pair_integration_v1/`：generated/active；父独立设计/最终审计及浏览器和交付记录目录；设计阶段design_audit.json核对已接收320对与计划的标签/位置暴露，明确completed_experiment=false；不含新训练权重。

- `scripts/check_frame_pair.py`：active，`--root CHECKOUT --out NEW_JSON [--prepared-only]`；独立检查1280条真实双题/重复任务、标签及位置暴露、模板token、训练/权重/评价和12子集原始计数及bootstrap；准备模式不代表实验完成。

- `tests/test_frame_pair_audit.py`：active，unittest；合成反例验证独立审计拒绝gold提示、错误第二答案、以重复替代联合、缺失/重复slot及组间图像变化，不生成实验标签。

- `scripts/check_frame_pair_review.py`：active，`--url http://127.0.0.1:PORT --out NEW_JSON`；真实Chromium核验本轮306题和历史诊断200题、图片、筛选与raw展开；交付时对真实结果页面运行。
- `artifacts/frame_pair_integration_v1/index.html`：active，手写只读统一入口；链接本轮真实结果和历史CPU诊断，准备期明确未完成，交付后按真实结果更新。

- `docs/frame_pair_integration_v1_report.md`：active；父集成中文综合报告，输入本轮真实raw/指标及独立审计，输出研究结论、边界和唯一下一步建议。
- `src/mirrorframe/frame_pair.py`: active同图双参照系/重复问题监督prepare/train/evaluate模块；已接收pair与base→完整模板检查、冻结训练输入、独立LoRA与单题C0raw。
- `scripts/run_frame_pair.py`: active顺序托管入口；冻结协议→smoke、正式训练、评价阶段PID/log/exit；成功索引保留并由报告器审计，不支持中断断点恢复。
- `tests/test_frame_pair.py`: active CPU真实性/问题与位置暴露/成对几何/固定smoke覆盖测试，unittest discovery运行。
- `artifacts/frame_pair_v1/`: generated协议、pair-slot训练输入、exposure、逐组完整模板token/mask、固定子集、运行索引和结果；由frame_pair生成。完整run/权重在忽略artifacts/runs，准备snapshot仅NAS。
- `src/mirrorframe/frame_pair_report.py`: active真实raw/训练/初始化/token审计与报告模块；完成runs→全分母指标/source_group区间/历史只读参照/逐题自含HTML。

- `docs/frame_pair_v1_report.md`: active中文双参照系实验交付；冻结协议/真实训练/612raw→结果、解释边界、成本、NAS权重与Git交接；配合results/report.md核验。

- `artifacts/frame_pair_integration_v1/`交付补充：result_audit.json、merged_artifact_audit.json、process_audit.json、browser.json/png、tests_delivery.log、review_service.json、delivery.json为本轮完整核验证据；review_service.log为仅本机可再生访问日志，不作为实验原始输出。

## 2026-10-19视觉证据依赖诊断

- `src/mirrorframe/occlusion.py`：active，prepare/verify/smoke/evaluate；已有框、原图和A模型→固定灰遮挡PNG、来源协议及真实预测，不训练。
- `src/mirrorframe/occlusion_report.py`：active，模块CLI；真实raw与冻结可用子集→覆盖、配对指标、中文报告和逐题HTML。
- `scripts/run_occlusion.py`：active，冻结准备→断线安全顺序smoke/评价及PID/log/exit记录，不支持自动断点恢复。
- `tests/test_occlusion.py`：active，unittest；合成矩形→越界拒绝、全位置可用性和像素隔离验证。
- `artifacts/occlusion_v1/`：generated，协议、几何、输入、运行索引、raw/指标/页面与审计；由occlusion和report模块生成。images为可再生NAS忽略PNG，完整runs与准备失败保留NAS，不进入普通Git。

- `scripts/check_occlusion_review.py`：active，--url/--out；真实页面与原始预测→306题卡/图片、60种筛选组合和raw展开浏览器证据。

- `scripts/check_occlusion_independent.py`：active，--root/--out；独立枚举/像素及实际842条raw/初始化权重身份/覆盖/整数计分/转移/source_group区间→最终审计JSON，不调用实验评分器。

- `docs/occlusion_v1_report.md`：active中文交付报告；真实遮挡raw/覆盖/独立审计→科研结论、成本、限制与唯一下一步，链接实际逐题页面。
- `artifacts/occlusion_v1/`交付补充：独立审计/浏览器/进程/测试/交付JSON与日志、结果manifest随Git；review_service.log为本机忽略的可再生服务日志；首次CPU准备失败保留独立runs目录。

## 视觉辅助准备 v1（已恢复执行，未完成）

- `src/mirrorframe/visual_prep_data.py`：活动候选冻结器；`python -m mirrorframe.visual_prep_data`读取旧reserve/隔离/接收清单，生成版本化顺序、首批盲包、抽检计划及哈希，不接收标签。
- `src/mirrorframe/visual_assistance.py`：活动运行时库；供新闭环调用，输入原图与当前问题，复用v3选择，输出实际密集姿态及C0/T/V1/V2/V3/V4/VT，不修改历史runner。
- `scripts/annotation/preannotate_visual_prep.py`：活动CLI；`--packet --out`调用原预标注组件，输出任务专属DINO/RTMW原始记录，无接收或训练。
- `tests/test_visual_assistance.py`：活动合成单测；验证隔离、失败原图回退、同源表示和冻结队列，不是实际模型实验。
- `data/annotations/visual_assistance_prep_v1/`：生成候选资产；由visual_prep_data生成，manifest记录输入/输出SHA、首批420候选及0新增接收，旧输入不变。
- `artifacts/visual_assistance_prep_v1/`：本阶段紧凑身份/运行证据目录；resource_map.json记录本checkout和只读NAS模型路径，后续运行索引在此保存；完整运行留在artifacts/runs。
- `src/mirrorframe/visual_prep_smoke.py`：活动准备/工具/推理CLI，`prepare|tools|model`固定旧train 10源图，保留7种表示、自主动作及指定真实动作的输入/raw/成本；初始assisted权重只读复用，不做正式评价。
- `scripts/annotation/review_visual_prep.py`：活动盲查页图生成器；`--run [--batch]`读取本批原图问题和完整真实预标注，生成6图/页原图与姿态对照及inspection_index；不生成任何审核结论。
- `artifacts/tool_views/visual_assistance_prep_v1/inspection/`：可重建盲查JPEG；上述脚本从冻结清单/真实预测生成，NAS保存，非新证据。
- `src/mirrorframe/visual_prep_audit.py`：活动独立工程核验CLI；从不可变实际raw重解析答案，逐图验哈希/原图回退/表示包含/预算/成本，写派生审计；保留首次state解析接线错误，不重跑模型。
- `src/mirrorframe/visual_prep_review.py`：活动审核编译器；读明确助手决定及真实预测，输出pending_packet和独立supervision；页面由visual_prep_page单独生成；第一遍pass不等于几何确认，人工/接收始终保持真实状态。
- `docs/visual_assistance_prep_v1_report.md`：活动中文阶段交付报告；汇总真实预标注/smoke、最终审计与待人工抽检缺口，不把计划量当成果。

- `scripts/annotation/detail_visual_prep.py`：活动放大复核图CLI；读取pending_packet与原图，输出四例/页目标框和编号姿态候选，不写审核结论。
- `artifacts/tool_views/visual_assistance_prep_v1/detail/`：上述CLI生成的可重建放大核查图，NAS保存，仅供审核，不进入模型输入。

- `src/mirrorframe/visual_prep_batches.py`：活动替补CLI；prepare按实际缺口和原冻结队列生成不可变分层盲包，ingest校验完整真实run并保存raw副本，供审核编译器合并读取，不改首批冻结输入。
- `tests/test_visual_prep_review.py`：活动合成测试；检验缺参考点不冒充有效题对、复核图身份、人工状态防伪及替补顺序/耗尽规则。
- `data/annotations/visual_assistance_prep_v1/assistant_geometry_review.jsonl`：助手实际逐点复核记录；显式框点修正、缺失、身份和排除理由，绑定原复核图/初查哈希；人工为空且未接收。
- `data/annotations/visual_assistance_prep_v1/replacements/`：visual_prep_batches生成的版本化替补盲包、选择与真实预标注副本；preparation.json和replacement_batches.json绑定输入/run/哈希，活动生成数据。

- `scripts/annotation/review_visual_replacements.py`：活动替补核查图CLI；--batch读取冻结盲包/真实预测，输出编号原图与最大人物候选对照图，候选不等于主体确认。
- `scripts/annotation/record_visual_replacement_review.py`：活动显式复核记录CLI；stdin接收逐例视觉判断、保留点和手工坐标，追加带证据哈希的助手记录，不推断或生成审核判断。
- `src/mirrorframe/visual_prep_views.py`：活动question-only工具缓存CLI；原图与原始问题→真实v3状态/七表示和执行身份，既有缓存按SHA复用，未使用监督标签。
- `artifacts/tool_views/visual_assistance_prep_v1/replacements/`：替补原图/候选姿态JPEG，review_visual_replacements生成，NAS保存，已绑定复核哈希的图不覆盖。
- `artifacts/tool_views/visual_assistance_prep_v1/automatic/`：visual_prep_views生成的实际七表示PNG，按candidate_views.jsonl索引和SHA保存NAS，失败原图回退不充当可用工具。
- `artifacts/visual_assistance_prep_v1/`补充：candidate_views.jsonl、candidate_views_execution.json及launch日志保存自动视图输入/输出/状态/身份；replacement日志对应原始预标注run。

- `scripts/annotation/render_visual_reviewed.py`：活动CLI；读取最终审核决定与原图，生成按决定哈希命名的审核专用叠图、reviewed_images索引和可选四例核查图；不进入模型输入。
- `src/mirrorframe/visual_prep_page.py`：活动CLI，`python -m mirrorframe.visual_prep_page`；读取实际候选/七表示/监督/smoke轨迹，生成本地review.html及筛选入口，不生成回执。
- `scripts/check_visual_prep_delivery.py`：活动独立审计CLI；核查冻结输入、顺序补位、隔离、原始记录、几何/标签、真实视图与接收状态，输出candidate_audit和交付manifest/有效候选抽检计划。
- `scripts/check_visual_prep_browser.py`：活动浏览器验收CLI，`--url --out`；Chromium验证实际卡片、筛选及全部图片解码，输出JSON/截图，不提交人工回执。
- `data/annotations/visual_assistance_prep_v1/assistant_final_audit.jsonl`：助手最终叠图复核及追加修正，绑定上一决定与实际查看图哈希；保留初查和逐点原记录，不冒充人工证据。
- `data/annotations/visual_assistance_prep_v1/`交付补充：delivery_manifest.json、delivery_pending_pairs.jsonl、delivery_spotcheck_plan.json由check_visual_prep_delivery生成，冻结412个有效待抽检题对与21个抽检组；处理全集计划单独保留。
- `artifacts/tool_views/visual_assistance_prep_v1/reviewed/`：render_visual_reviewed生成的审核专用PNG及最终复核JPEG，NAS保存；reviewed_images.json绑定决定/图像SHA，复核证据图不覆盖。
- `artifacts/visual_assistance_prep_v1/`交付补充：run_index/cost_summary记录真实运行身份与组件成本；candidate_audit、reviewed_images、browser_check、process_audit、交付测试/渲染/编译日志及review_service记录验证和访问状态。紧凑JSON/日志/HTML/截图随Git；完整run与渲染图在NAS，原始失败日志保留；持续追加的review_service.log仅留NAS不跟踪。

- `src/mirrorframe/visual_questions.py`：活动正式中文问题导出CLI；读既有接收/待抽检资料，生成问题白名单、独立监督/审核/来源与固定smoke清单；提供内容身份和逐题运行时白名单。
- `src/mirrorframe/visual_question_tools.py`：活动真实工具CLI，`smoke|all`；读冻结正式题，按完整解析/图像/后端身份共享实际定位，输出逐题七表示映射、成本与不可变执行缓存，旧记录不覆盖。
- `tests/test_visual_questions.py`：活动合成单元测试；核查问题修订/后端变化缓存失效、完整配对、运行时监督隔离及单表示渲染失败的审计分母。
- `data/annotations/visual_questions_v2/`：visual_questions生成的正式题版本；manifest绑定旧输入、1770题、独立答案/审核/来源、原21组抽检和固定10源图smoke，新增仍待接收。
- `artifacts/visual_questions_v2/`：本轮紧凑运行/审计目录；工具入口保存实际执行JSON、逐题视图和运行索引，完整run在artifacts/runs，不包含新权重。
- `artifacts/tool_views/visual_questions_v2/`：visual_question_tools按执行内容身份生成七表示PNG，NAS保存，可由真实缓存重建；不计新增源图。

- `src/mirrorframe/visual_question_smoke.py`：活动新增train固定小smoke CLI；读取正式题和真实工具缓存，使用旧已验收adapter执行C0/T/V2/V3及自主/指定实时动作，保存120条输入/raw/成本，不读标签。
- `src/mirrorframe/visual_question_audit.py`：活动审计CLI，`smoke|all|model`；独立检查题目/缓存/图像/七表示及实际回答一致性、实际成本与各划分统计，不评分答案。
- `artifacts/visual_questions_v2/`补充：smoke_inspection_index和smoke_visual_review保存固定10例真实查看图SHA与助手结论，仍非人工；smoke_audit核验实际工具视图，不推断定位准确率。

- `src/mirrorframe/visual_question_review.py`：活动人工回执导入CLI，`--receipt FILE [--parent DIR]`；复用原抽检组规则，验证真实检查快照，输出追加版本/组批准/正式已接收清单；问题修订只改变对应题身份。
- `src/mirrorframe/visual_question_page.py`：活动本地页面CLI；复用既有canvas修改和回执导入/导出交互，展示原21组正式题/标签/审核几何及独立真实观察；不自动签收或提交服务器。
- `src/mirrorframe/visual_training_prep.py`：活动训练准备CLI，`protocol|build|check`；冻结六组配置/实际视图预览与接收清单，验证真实处理器mask和meta-only独立LoRA初始化，不包含训练执行。
- `tests/test_visual_question_review.py`：合成回执/训练门槛测试，检验原组扩审、真实人审与批准分离、缺失/歧义拒绝和局部题目修订；不产生实际人工回执。
- `artifacts/visual_questions_v2/training/`：visual_training_prep生成六组协议、预览/已接收清单及mask/init核验；完整目标1760名义更新/9310正式回答，尚未训练，新数据待接收。
- `data/annotations/visual_questions_v2/revisions/`：真实回执导入后才生成的追加版本目录；每版本保留原回执、父manifest、修改题目身份/监督/审核几何和实际组接收状态，目前没有真实回执。

- `scripts/check_visual_question_browser.py`：活动浏览器验收CLI，`[--final]`；检查21组回执交互/错误扩审、真实工具/回答页面与图片，合成下载仅临时存储并丢弃，输出browser证据。
- `scripts/check_visual_training_prep.py`：活动六组独立核验CLI，`[--formal GROUP]`；逐序列检查题目/视图/答案/划分/重复与更新数、meta/mask证据；正式模式拒绝待接收或不足目标的清单，不运行训练。
- `docs/visual_questions_v2_report.md`：活动中文本阶段报告；记录正式问题修复、真实观察/smoke、人工回执路径、六组准备及尚未完成项，供最终结果检查。
- `artifacts/visual_questions_v2/`补充：review.html为显式人工回执页面，observations.html为实际自动观察/回答只读页；receipt_schema_check、browser_development、训练optimizer_base_reference等记录独立核验。浏览器失败日志保留，合成回执不保存为真实人审。

- `artifacts/visual_questions_v2/input_audit.json`与`preservation_check.json`：生成的独立输入/保存核验；1770正式题逐项关联原中文问题、标签与英文来源，22项旧输入/产物/身份SHA不变；不重复大权重或旧图片全量核验。

- `artifacts/visual_questions_v2/pause_record.json`：用户暂停生成的终态交接记录；绑定已核实主机/PID/exit130、1370题部分映射SHA、未提交NAS缓存及恢复边界，runner原始失败状态保留。

- `artifacts/visual_questions_v2/continuation_preflight.json`：暂停后继续前的实际检查；绑定1370题/685完整执行缓存SHA、原部分映射和不变源码/问题/后端身份，供新run复用验证。all_tools_continuation_launch.log保留新run独立日志，原暂停日志不覆盖。

- `artifacts/visual_questions_v2/`最终交付证据：all_audit/成本汇总绑定1770题、885执行与6195图；representation_exception记录真实V3/V2相同的单例；run_index保留四次运行源码/终态及NAS资源；process_audit记录计算退出/只读服务；delivery_manifest与completion_audit绑定已审计输出、测试及目标要求。由冻结缓存/raw/现有审计汇总生成，训练未启动，人工接收为0。
- `artifacts/visual_questions_v2/training/`最终生成清单：六组preview和accepted_only JSONL及manifest/audit，共14080预览任务；生成器visual_training_prep、独立检查scripts/check_visual_training_prep.py，未接收数据不能满足640源图正式组入口。
- `artifacts/visual_questions_v2/browser_final.json/png`、`tests_delivery.log`：最终浏览器与完整209测试证据；完整页面1770观察/120smoke，合成回执丢弃。源码/紧凑记录随Git，6195生成PNG与完整运行目录依run_index保留NAS。

- `artifacts/visual_questions_v2_parent_review/audit.json`：2026-10-21对e6381b2交付的独立只读复算记录；读取冻结交付manifest、正式输入/监督、执行缓存、smoke和训练清单，核对968项SHA、1770题计数/映射、14080训练预览、21组及70张PNG抽样。由本次CPU审查生成；活动紧凑证据，未执行模型/训练，全量图像和209测试沿用已绑定记录。当前下一阶段顺序在implementation_plan，复核摘要在progress。

- `scripts/accept_visual_batch_confirmation.py`：活动数据接收CLI；保留用户2026-10-23批量确认原文，将冻结412待接收源图导出追加接收版本和同身份观察映射，不生成逐图人审回执、不执行工具。
- `data/annotations/visual_questions_v2/revisions/user_confirmed_20261023/`：上述CLI生成的实际接收版本；manifest、批量用户确认、问题/监督/审核/来源与组状态，问题标签不变，逐项human_review未枚举，evidence_verified=false。
- `artifacts/visual_questions_v2/revisions/user_confirmed_20261023/`：接收CLI与visual_training_prep生成；复用885缓存的1770题映射、接收审计及六组正式训练清单/协议/mask检查，新增640正式训练源图目标全部就绪；模型实验输出另存专属run。

- `scripts/run_visual_sft_stage.py`：活动tmux阶段调度CLI，--config JSON；独立checkout/GPU工作进程依次训练和评价指定三组，失败保留并继续独立组，全部完成后核验初始化/更新数、合并训练成本、生成19单元报告并执行完整unittest；不启动RL，最终状态待验收。

- `src/mirrorframe/visual_training.py`：活动六组正式训练/verify CLI；已接收清单与相同base→独立LoRA、原始步骤/token/显存/实际LR、最终adapter、初始化和真实保存权重验证，支持8微批smoke。
- `tests/test_visual_training.py`：训练暴露/隔离、重复顺序、LR与保存权重复算测试；合成临时数据，无正式模型运行。
- `src/mirrorframe/visual_sft_eval.py`：活动19单元统一评价CLI；只读正式题/真实工具缓存/最终adapter，输出独立raw/成本/运行身份，不读gold评分。
- `src/mirrorframe/visual_sft_report.py`：活动全19单元严格复算/配对bootstrap/中文报告和逐题页CLI；独立复算区分JSON对象/数组并拒绝重复键；原始预测和监督分离读取，全部失败保留主分母，校准选择至多两个动作；覆盖预登记V640内T→V2、V2→V3、V3→V4及V2→VT配对比较。
- `tests/test_visual_sft_eval.py`：评价白名单、严格JSON对象/数组/重复键边界及全矩阵报告测试，核对四项预登记表示比较及其三划分区间；临时合成结果不冒充真实实验。
- `tests/test_visual_stage_launcher.py`：调度失败隔离测试；模拟子进程证明训练失败跳过对应评价但继续其他组，核查checkout/PYTHONPATH/GPU分配。
- `artifacts/visual_sft_v1/`：活动紧凑阶段索引；launch.json绑定接收版本、两checkout/GPU、六组/9310回答目标及NAS输出；smoke保存8微批真实更新/权重独立核验，完整权重和raw输出在launch.output与smoke原run。

- `scripts/check_visual_sft_delivery.py`：活动最终验收CLI，`--resource-root PARENT [--preflight]`；六组/19单元/9310raw及报告测试全部完成后，复用训练/评价复算核验真实权重、初始化、更新和整数成绩，逐run核对实际source_snapshot/SHA及公共核心模块一致性，保留Git字段而不将resource-root提交冒称执行来源，浏览器核验490题与全部实际图片/筛选/原始输出，生成acceptance.json/png。preflight只检查环境，不生成通过验收记录；verify复算生成器可能同内容重写原verification.json，验收时另核对前后SHA。
- `tests/test_visual_sft_delivery.py`：验收终态拒绝、六组完整性、快照SHA匹配/篡改/缺失及真实unittest日志解析测试；覆盖OK后缓冲stdout，不运行模型或产生真实验收记录。

- `artifacts/visual_sft_v1/completed/`：已完成组的紧凑Git备份；从launch.output各组完整run逐字复制训练config/init/steps/examples/summary/verify及评价config/status/raw，manifest绑定原始路径与SHA。六组全部已备份，各自分母/校验见manifest；生成时pending字段保留历史快照，当前整体已通过父acceptance验收。权重/完整source_snapshot仍在NAS。

- `artifacts/visual_sft_v1/progress_review_20261023.json`：本轮只读CPU核查生成的时间戳快照；输入为stage状态及V640/R640/T640完成组的manifest/紧凑备份/原始run，输出三组27项哈希、5880raw分母/解析/预算及训练身份一致性记录。不是准确率报告或最终验收；实时状态以progress链接的run为准。

- `artifacts/visual_sft_v1/source_review_20261023.json`：活动阶段CPU来源核查记录；输入9份已产生的训练/评价config与source_snapshot，逐份验证83个Python模块及公共核心模块SHA，保留worker归属和原Git字段；生成器为check_visual_sft_delivery.source_identity的只读调用，后续全12份在最终验收再次覆盖。无模型运行或中间准确率分析。

- `scripts/summarize_visual_view_density.py`：活动CPU报告CLI，`--views JSONL --output NEW_DIR [--plot]`；从实际point_positions/edges/fallback按split与execution_key去重，失败计0点，输出源图级V2/V3点数和V4边数分布、均值、输入/生成器SHA及可选独立SVG/PNG。绘图可使用进程局部缓存依赖，不修改训练环境，不读取答案或运行模型。
- `tests/test_visual_view_density.py`：活动CPU元数据测试；合成配对记录检查执行去重、失败保留0点/边及冲突拒绝，不进行绘图或推理。
- `artifacts/visual_sft_v1/rendered_geometry/`：上述CLI生成的885源执行/1770题实际可见点边统计counts.json、分划分SVG/PNG图及manifest；原输入为已接收revision的all_question_views，283失败保留0点，V4点位与V3相同。图不是定位正确率或新证据；原工具available点统计不能替代本统计。绘图使用`/root/.cache/spatialframe-report-plot-deps`隔离依赖（matplotlib3.10.9/numpy2.2.6），只在生成图的子进程PYTHONPATH使用；模型/训练共享环境未安装或升级。

- `docs/visual_sft_v1_report.md`：活动中文主干报告；输入六组真实raw/训练成本/统一指标与独立验收，输出19单元整数成绩、主配对区间、左右/失败/成本解释、候选动作及下一Agent顺序；无新模型运行。
- `artifacts/visual_sft_v1/results/`：可随Git交接的紧凑完整指标/run索引/原报告/verification及重定位逐题HTML；原metrics等逐字复制自launch.output/results，HTML由visual_sft_report.write_page用同490题/9310raw重建相对图片链接。source_manifest保存原生成清单，当前manifest绑定重定位输出；无改分或推理。
- `artifacts/visual_sft_v1/index.html`：活动只读统一入口；父交接根据验收后的指标/报告生成主结果导航、开发边界和实际点数图，链接短路径逐题页、指标、验收、模型索引和紧凑raw；沿用127.0.0.1:8776服务。
- `artifacts/visual_sft_v1/model_index.json`：父交接从六training.json汇总base revision与全部adapter路径/完整SHA及更新身份；NAS权重需迁移、不上传普通Git，不是重新下载或生成权重。
- `artifacts/visual_sft_v1/training_costs.json`、`stage_status.json`、`worker_0.json`、`worker_1.json`、`report.log`、`tests_delivery.log`：从完整run逐字复制的终态/成本/226测试紧凑证据。controller终态pending_acceptance是父验收前的真实快照，最终以acceptance/delivery为准，不回写历史状态。
- `artifacts/visual_sft_v1/acceptance.json/png`：check_visual_sft_delivery对已完成六组/19单元的真实最终验收，包含实际权重/源快照/整数指标/完整测试/490卡片与1715图筛选raw检查及截图；标签来源evidence_verified=false保留。
- `artifacts/visual_sft_v1/verification_before_final.json`、`verification_rewrite_guard.json`：父验收包装器在复用verify前后记录六verification.json SHA并与紧凑原始manifest一致性核对，证明同内容重写未改变字节；不是模型重新运行。
- `artifacts/visual_sft_v1/environment_process_audit.json`：父只读核查12份Python/依赖/基础模型元数据一致、所属主机训练/评价/报告/测试/worker/controller退出及tmux自然结束；不重哈希未变的基础模型或干预他人进程。
- `artifacts/visual_sft_v1/independent_integer_review.json`：独立子agent严格raw复算后返回19×3划分整数表，父与正式metrics逐项对照57单元；记录方法与metrics SHA，不以缓存答案替代独立解析。
- `artifacts/visual_sft_v1/portable_browser.json`、`portable_review.png`、`index_check.png`：重定位结果页与新统一入口的真实浏览器核验；输入同原始已验收raw/图片，验证490卡片/1715图/筛选raw及入口8链接与点数图，区别于原路径acceptance截图。

- `artifacts/visual_sft_v1/delivery.json`：父交接的逐项完成审计与紧凑文件/文档SHA索引；输入真实数据接收、六组训练/19单元评价、226测试、原/重定位浏览器和来源/进程验收，记录已通过项、可选未运行项、下一阶段未启动、NAS/Git资源分层和回环服务。排除自身哈希；最终Git正常推送与远程SHA在交付消息核实，不制造自引用提交。

## V3选择性Agent v1（已完成开发实验，2026-10-24）

|文件/目录|用途与调用方式|输入→输出|状态|
|---|---|---|---|
|src/mirrorframe/visual_agent_dialogue.py|被本轮runner/trainer调用的纯答案对话与单次调度|图像/问题/实际返回→history/strict action/成本|active|
|src/mirrorframe/visual_agent_data.py|prepare及train-only构造；内容寻址cache|接收版本/V640/真实cache/教师raw→冻结协议/2560回合|active|
|src/mirrorframe/visual_agent_training.py|controller调用，继续原V640 LoRA|加权回合→steps/adapter/初始化及保存验证|active|
|src/mirrorframe/visual_agent_run.py|python -m mirrorframe.visual_agent_run；版本化入口|冻结资源→smoke/teacher/六模式raw|active|
|src/mirrorframe/visual_agent_report.py|report入口严格复算、验证不可覆盖备份并生成简单逐题页|完整raw/独立标签→metrics/区间/分离缓存与实际执行成本/HTML/紧凑记录|active|
|scripts/run_visual_agent_stage.py|tmux内持久单卡依赖调度|--output/--gpu→子进程日志/status/完整阶段|active|
|tests/test_visual_agent_v1.py|unittest；接口/失败/权重/mask/隔离|合成策略及真实processor→测试结果|active|
|artifacts/visual_agent_sft_v1/|本轮生成器visual_agent_*；protocol/launch/manifest定位|冻结协议、inputs、compact raw、指标、adapter索引|generated；紧凑记录Git，权重/full run NAS|
|tests/test_visual_agent_report.py|unittest；独立raw/schema/分母/预算及备份不可覆盖及依赖映射核验|合成raw→整数/失败测试结果|active|
|scripts/check_visual_agent_delivery.py|最终CPU/browser验收；--preflight先查既有浏览器|完整run/raw/测试日志→acceptance.json/png|active|
|docs/visual_agent_sft_v1_report.md|中文阶段报告；结合协议/raw阅读|冻结设计/真实训练评价→结果与证据边界|active，最终报告|
|scripts/continue_visual_agent_evaluation.py|tmux内版本化续接，显式映射已完成依赖（CIFS不依赖symlink）；GPU检查至多60秒|已完成训练+0回答启动失败→新完整评价run/报告/测试|active|
|tests/test_visual_agent_continuation.py|unittest，GPU等待界限和未完成依赖拒绝|合成资源状态→无GPU运行的调度测试|active|


- `artifacts/visual_agent_sft_v1/completed/`：visual_agent_report从原训练run及新完整评价run复制的紧凑教师/2560监督回合/训练steps/六组2940raw/三轮live记录，compact_manifest绑定源路径与SHA；generated，Git备份，不含权重。
- `artifacts/visual_agent_sft_v1/results/`：visual_agent_report读取冻结标签与raw生成的五划分metrics、35比较、pipeline_costs、live_summary、verification、report.md及review.html，manifest绑定全部文件；generated，已验收；相对图像引用同NAS资源checkout。
- `artifacts/visual_agent_sft_v1/acceptance.json/png/log`、`cpu_*_audit.json`、`final_diagnostics.json`：最终验收脚本、只读CPU独立审计及父raw描述性检查的输出；输入真实raw/权重/config/steps/浏览器，输出整数/区间/成本/违例类型和截图；generated，不改变评分或人工证据状态。
- `artifacts/visual_agent_sft_v1/launch*.json`、`model_index.json`、`hardware.json`、`*_checkpoint.json`、`compact_manifest.json`：冻结/启动/模型与紧凑证据身份索引；原中间状态保留，最终状态以acceptance及delivery为准；generated，Git，所指完整run和adapter仅NAS。
- `artifacts/visual_agent_sft_v1/failures/`：父交接逐字保存零回答GPU检查失败及CIFS设置失败日志、状态和源码；generated，历史失败，不能当作有效评价或恢复断点。
- `artifacts/visual_agent_sft_v1/review_server.json/log`：父进程启动的回环8777只读服务身份/日志，服务目录为spatialframe_tasks以解析跨checkout图片；generated，json随Git，活动log仅本地并在.git/info/exclude排除，运行服务保留，日志会继续增长，不作为不可变实验记录。
- `artifacts/visual_agent_sft_v1/delivery.json`、`stage_status.json`、`dependency_paths.json`、`tests_delivery.log`、`controller*.log`、`continuation_controller*.log`：父交接汇总或从完整run逐字复制的完成/路径/测试/调度证据，delivery绑定最终紧凑文件及文档SHA、进程退出与资源分类；generated，最终交付记录，排除自身与活动HTTP日志的哈希。

## 单次V3 Pipeline与RL/SFT对照（2026-10-24，active）

|路径|用途、使用、输入/输出及状态|
|---|---|
|`src/mirrorframe/pipeline_resources.py`|active库；prepare冻结历史数据/权重/自动观察身份及32题清单，Replay用精确图像/问题/后端索引；输出版本化协议/manifest。|
|`src/mirrorframe/pipeline_v1.py`|active CLI；online/replay/evaluate/live/smoke/rl/sft/report统一入口；图像/当前题/checkpoint→真实动作、V3、答案和成本；无gold进入推理。|
|`src/mirrorframe/pipeline_training.py`|active训练适配；共同Agent+train轨迹/标签→GRPO或墙钟预算追加SFT、token概率/梯度日志和final adapter；正式执行待smoke。|
|`src/mirrorframe/pipeline_report.py`|active报告库；完整raw/标签/身份→4410主单元＋490锚点、配对bootstrap、成本、模型索引及HTML；缺失依赖拒绝报告成功。|
|`scripts/run_pipeline_v1.py`|active tmux依赖controller；冻结资源/完成smoke→单GPU顺序训练评价；输出UTC run、PID/日志/status，不重试或部分恢复。|
|`scripts/probe_pipeline_logprobs.py`|active有限兼容性探针；固定train sampled→逐prefix/整段/采样logprob比较；不更新模型，输出probe.json。|
|`tests/test_pipeline_v1.py`|active unittest；合成动作/张量→派发、失败、前缀、精确key、GRPO梯度/clip及最终验收缺失/重复/冻结保护验证，不冒充真实实验。|
|`docs/method_pipeline_v1.md`|active方法定义；对照实际代码的推理/训练图、接口、目标/mask、可见信息与局限；随实验证据更新。|
|`docs/pipeline_runbook.md`|active操作手册；资源、环境、单题/批量/训练/controller命令及恢复限制，输入本地资源，输出可审计run。|
|`artifacts/visual_agent_rl_v1/`|active/generated紧凑协议、精确replay manifest、inputs、原始用户任务、controller/probe日志及后续报告/验收；生成器为pipeline_resources/pipeline_report/pipeline_accept、controller及独立CPU/测试/浏览器审计；当前正式训练运行中，最终状态见progress与acceptance。|
|`artifacts/runs/*pipeline*`、`*logprob*`|generated/NAS；本轮实际smoke/失败/探针/后续正式运行的原始输出、源码快照、真实图像与权重；以各identity/config/status为准，普通Git不保存完整run。|
|`src/mirrorframe/pipeline_accept.py`|active验收库；accept --smoke冻结实际32轨迹证据，正式启动后禁止重写freeze；accept读取完整训练/预算/报告与独立审计、浏览器、测试、进程记录，缺依赖返回not_complete，成功写acceptance。|
|`scripts/probe_pipeline_padding.py`|active有限数值探针；固定train接口raw→相同右pad宽度/逐位置BF16输出头的逐prefix与整段概率/梯度、CPU副本单步更新比较，模型权重不变；候选未通过梯度/更新阈值，已拒绝；原始输出见artifacts/visual_agent_rl_v1/padding_probe/。|


### 工具后左右偏移诊断（tool_response_bias_v1，已完成）

- `src/mirrorframe/tool_response_bias_v1.py`：active，`python -m mirrorframe.tool_response_bias_v1 prepare|run`；输入既有V640协议、train公共输入、离线标签和真实工具缓存，输出冻结样本、人工控制图及五条件精确raw，不训练。
- `tests/test_tool_response_bias_v1.py`：active，unittest discovery；合成输入验证五条件差异、unavailable无新增图、控制图不篡改tool和标签隔离。
- `artifacts/tool_response_bias_v1/`：generated，入口prepare生成protocol/selection/smoke/labels/bindings与controls；execution保留tmux运行日志。控制图是输入消融，不是真实工具产物。完整run保留NAS，紧凑raw、报告与验收证据随Git。

- `src/mirrorframe/tool_response_bias_report.py`：active，模块CLI接受完整RUN；离线标签与五条件raw生成总体/全部分层指标、四比较source bootstrap、逐题迁移及静态页面。
- `scripts/audit_tool_response_bias_inputs.py`：active，接受RUN；CPU重建真实processor输入/视觉token，核验历史/图像SHA/复用/输出解码，写RUN/input_audit.json。
- `scripts/audit_tool_response_bias_scores.py`：active，接受RUN；独立严格JSON解析复算整数分母和迁移，与results交叉核对，写independent_scores.json。

- `scripts/check_tool_response_bias_page.py`：active，沿用既有Playwright/本地HTTP核查方式，验证128卡片/640原文面板/全部真实图片，生成浏览器证据与截图，关闭临时服务。
- `scripts/rebuild_tool_response_bias_controls.py`：active，读取冻结bindings与原图，按原RGB/LANCZOS尺寸规则重建缺失控制图并核对SHA，已有文件只核验。PNG仅NAS，bindings随Git。

- `scripts/finish_tool_response_bias_analysis.py`：active，核实formal_launch指定的同主机实时PID/start_ticks，仅观察该进程终态后顺序启动CPU输入审计/报告/独立复算/浏览器核查；无推理重试、GPU等待、训练或Git动作。execution/analysis_status.json保留各命令与终态。

- `artifacts/tool_response_bias_v1/user_request.txt`：active，本轮用户原始要求，只作范围与交付核对；输入为用户附件，不进入模型。`.gitignore`新增本轮controls生成目录，SHA与重建命令由bindings/资源索引保存。

- `docs/tool_response_bias_v1_report.md`：active，中文诊断报告；输入冻结样本与真实raw，给出C结论、四比较/区间、迁移、成本、限制和唯一建议，不授权后续实验。
- `artifacts/tool_response_bias_v1/completed/`：generated/tracked，正式与smoke紧凑原样raw/config/status/input_audit；compact_manifest绑定NAS来源与SHA。
- `artifacts/tool_response_bias_v1/results/`：generated/tracked，metrics/transitions、独立分数区间复算、128题静态页/截图、浏览器与交付审计，由report/audit/check脚本生成。
- `artifacts/tool_response_bias_v1/resource_index.json`、`compact_manifest.json`：generated/tracked，Git/NAS/可下载/可重建分类、推理snapshot与模型身份、紧凑副本来源/SHA。

- `src/mirrorframe/conservative_router.py`：active，prepare/fit/evaluate/live CLI；输入旧fit真实反事实与冻结回答模型，输出源图交叉验证、保守岭路由和保留来源/校准/在线原始生成。
- `tests/test_conservative_router.py`：active，unittest；合成输入检验岭最优性、训练内标准化、阈值及无收益回退。
- `docs/conservative_router_v1_protocol.md`：active，保守路由前瞻协议；规定选择规则、来源隔离与开发门槛，不改旧实验。
- `artifacts/conservative_router_v1/`：generated，由conservative_router模块产生协议、分折/样本清单、工具绑定、OOF结果和路由头；紧凑证据Git，完整run/特征/视图与冻结权重NAS，输出不代表独立人工证据。

- `scripts/run_conservative_router.py`：active，顺序执行冻结路由保留集/校准与实际在线；每次至多一张空卡，等待至多30秒，无推理重试，输出launch/controller状态。

- `scripts/audit_conservative_router.py`：active，接受--run；独立SVD复算全部源图折/候选/选择和岭头，核对真实token/图像/特征/评分/在线后端及门槛，归档紧凑证据。

- `docs/conservative_router_v1_report.md`：active，本阶段中文交付；输入冻结选择和完整真实生成/独立审计，报告正负迁移、对照同分、在线退化、成本/资源边界和下一动作。
- `artifacts/conservative_router_v1/completed/`：generated/tracked，审计器从唯一NAS run复制原始评价/在线raw/config/status及实际后端raw，SHA见compact_manifest；不含权重和原hidden向量。

- `src/mirrorframe/utility_policy.py`：active，prepare/fit CLI；输入已核验fit D/T反事实、分折和公开特征，输出同起点期望收益/动作监督策略、检查点选择、冻结保留来源。
- `src/mirrorframe/utility_policy_run.py`：active，smoke/reload/evaluate/live CLI；输入冻结策略与回答模型，输出真实采样/奖励/REINFORCE更新重载证据及七条件评价/实际在线，gold只进入生成后的奖励。
- `scripts/run_utility_policy.py`：active，顺序执行smoke→另进程reload→evaluate→live；选中策略相同时明确跳过评价、保留新来源；至多一张空卡、30秒有界等待、无推理重试，输出run/controller状态。
- `tests/test_utility_policy.py`：active，unittest；合成相反收益、采样梯度和仅成本差验证更新方向及奖励。
- `docs/utility_policy_v1_protocol.md`：active，直接收益策略前瞻协议；定义目标、同起点控制、数据边界、真实更新与放宽的探索性RL门槛。
- `artifacts/utility_policy_v1/`：generated，utility_policy及runner产生协议/清单/绑定、训练/OOF/策略头和真实核验证据；紧凑记录Git，完整run/特征/视图/原冻结模型NAS。

- `scripts/audit_utility_policy.py`：active，接受--run；NumPy独立复算Torch期望收益/监督Adam与全部折/检查点选择，Torch独立复算真实采样NumPy REINFORCE；核验token/图像/奖励/另进程重载并归档原始证据。

- `docs/utility_policy_v1_report.md`：active，直接收益阶段交付；报告选择失败、明确未运行评价、真实采样/奖励/非零更新/重载与下一配对目标。
- `artifacts/utility_policy_v1/completed/`：generated/tracked，audit_utility_policy复制实际smoke原始记录/更新头/奖励与另进程reload状态，compact_manifest绑定NAS原始SHA；不含原hidden/大模型。

- `src/mirrorframe/paired_policy.py`：active，prepare/fit CLI；输入已核验逐题D/T反事实和源图分折，输出配对期望收益/匹配边际动作监督训练、所有检查点和选择，不将配对信息传入策略。
- `src/mirrorframe/paired_policy_run.py`：active，smoke/reload/evaluate/live CLI；逐题独立真实生成，生成后聚合源图奖励并验证策略梯度/重载，输出版本化原始证据。
- `scripts/run_paired_policy.py`：active，顺序采样→重载→有条件七模式评价/在线；相同选中策略跳过效果评价并明确记录，单GPU有界等待。
- `tests/test_paired_policy.py`：active，unittest；枚举独立动作验证配对期望、来源配对检查、真实采样梯度和更新方向。
- `docs/paired_policy_v1_protocol.md`：active，配对目标前瞻协议；定义奖励/监督、输入隔离、冻结选择和继承门槛。
- `artifacts/paired_policy_v1/`：generated，paired_policy模块与runner产生协议/绑定、完整检查点/OOF/训练、真实采样与审计记录；紧凑证据Git，大模型/hidden/完整run和视图NAS。

- `scripts/audit_paired_policy.py`：active，接受--run；用独立NumPy解析梯度/Adam复算全部源图折及保存检查点、Torch反核实际配对REINFORCE梯度，并校验逐题输入/视图/采样奖励/另进程重载。

- `docs/paired_policy_v1_report.md`：active，配对目标交付；报告选型失败/明确未跑评价、成本独有实际采样梯度、事后随机期望与强阈值对照差异、资源和下一表示检验。
- `artifacts/paired_policy_v1/completed/`：generated/tracked，audit_paired_policy从唯一NAS run复制smoke原始记录/联合奖励更新头及另进程reload；compact_manifest绑定SHA，原hidden与权重不在Git。

- `src/mirrorframe/hidden_router.py`：active，prepare/fit CLI；复用SHA绑定hidden与D/T，源图折内残差岭比较完整2560/投影32，输出冻结选择、强起点和匹配/打乱控制头。
- `src/mirrorframe/hidden_router_run.py`：active，smoke/reload/evaluate/live CLI；真实公开hidden路由与残差头采样更新/重载、八条件及实际在线，不把gold送模型。
- `scripts/run_hidden_router.py`：active，CV新增信息通过后顺序执行GPU采样/CPU重载/评价/在线，否则明确跳过所有新GPU阶段；单GPU、30秒有界等待。
- `tests/test_hidden_router.py`：active，unittest；对偶与独立原始岭解一致、强基线保护与公开hidden有限性/缩放不变性。
- `docs/hidden_router_v1_protocol.md`：active，完整隐藏表示前瞻协议；固定候选范围、折内预处理、强控制、输入隔离和入口门槛。
- `artifacts/hidden_router_v1/`：generated，hidden_router模块/runner生成输入hidden清单、协议、OOF/小头/控制与实际结果；紧凑记录Git，原hidden/权重/图像与完整run在NAS。

- `scripts/audit_hidden_router.py`：active，--run CPU审计；逐向量SHA/投影/源图隔离验证，独立增广最小二乘+SVD复算全部候选、选择与强起点，输出有效复杂度和明确未运行GPU阶段证据。

- `docs/hidden_router_v1_report.md`：active，完整隐藏表示交付；列出全部16候选、有效复杂度、独立核验、明确未运行GPU阶段、资源和工具后校验方向。
- `artifacts/hidden_router_v1/completed/`：generated/tracked，audit_hidden_router复制无新GPU阶段的终态controller，compact_manifest绑定SHA；原hidden属于旧collect，不复制或伪装新生成。

- `src/mirrorframe/posttool_verifier.py`：active，prepare/fit CLI；输入真实训练候选及工具后公开置信度，源图CV选择低维答案校验器，输出协议、OOF/控制和选中头；无gold/跨题信息输入策略。
- `src/mirrorframe/posttool_collect.py`：active，--output [--smoke]；单GPU采集T/O置信度，核对原答案输入token/图像/模型身份，输出原始前向及候选复用证据，不生成新答案。
- `scripts/run_posttool_verifier.py`：active，单GPU顺序smoke→训练来源collect→CPU fit；有界30秒等待、无推理重试，无保留集评价。
- `tests/test_posttool_verifier.py`：active，unittest；验证公开置信度、候选相同处理、仅公开不同候选拟合和来源模式匹配打乱。
- `docs/posttool_verifier_v1_protocol.md`：active，工具后校验前瞻协议；定义采集绑定、特征/候选/控制与阶段边界，不追改旧实验。
- `artifacts/posttool_verifier_v1/`：generated，posttool_verifier与collector生成协议/清单、置信度原始数据、OOF/控制头和审计；紧凑记录Git，完整run/重建视图/原模型NAS。

- `scripts/audit_posttool_verifier.py`：active，--run独立CPU审计；重建图像/token/置信度，SVD复算源图CV和控制头、匹配打乱与选择，归档真实前向/旧答案复用证据，明确未完成保留/在线/RL。

- `docs/posttool_verifier_v1_report.md`：active，本轮结果/审计/资源交付与下一步；输入training/audit/completed，记录未超过强起点、未进入RL。

- `src/mirrorframe/box_observation_probe.py`：active，prepare/run/report CLI；输入冻结自动执行、训练来源及Control模型，输出纯框与匹配O真实回答和机会评分；不恢复非关节点失败。
- `scripts/run_box_observation_probe.py`：active，单GPU顺序smoke/collect/report；输入冻结协议，输出唯一UTC-host run与终态，最多30秒GPU等待，无重试。
- `tests/test_box_observation_probe.py`：active，unittest；验证自动几何、仅关节点失败解耦、不可用/不修复与渲染输入不变。
- `docs/box_observation_probe_v1_protocol.md`：active，运行前范围、控制与机会门槛；与机器协议共同约束本轮，不代表RL准入。
- `artifacts/box_observation_probe_v1/`：generated，box_observation_probe生成冻结清单/执行绑定/结果、独立审计和紧凑raw；完整视图/模型/教师记录留NAS。
- `scripts/audit_box_observation_probe.py`：active，--run独立CPU核验；输入自动执行与真实回答，重建几何资格/像素/token/文本、源图分组指标及机会门槛，输出审计与紧凑证据归档。

- `docs/box_observation_probe_v1_report.md`：active，纯框对照的完整分母结果、审计、运行交付及下一阶段；输入results/audit及owner_label_diagnostic，输出无匹配增益结论。

- `src/mirrorframe/person_owner.py`：active，PersonOwnerLocator供probe/未来在线调用；只接收原图和问题，在原V3人物检测后按公开人物词过滤，保留原目标/pose及未筛选候选。
- `src/mirrorframe/owner_repair_probe.py`：active，prepare/locate/answer/report CLI；冻结全部训练分母与公开变化执行，真实CPU定位/GPU回答、复用不变候选并评分，输出原始证据与结果。
- `scripts/run_owner_repair_probe.py`：active，顺序CPU locate→单GPU answer→CPU report，最多30秒GPU等待、无推理重试，输出UTC-host run和进程终态。
- `tests/test_person_owner.py`：active，unittest；合成人物/服饰检测和pose验证完整词匹配、选择前过滤、目标不受过滤、不可用与函数恢复。
- `docs/owner_repair_probe_v1_protocol.md`：active，人物类型修正前瞻协议；限定训练来源、公开影响筛选、实际执行、对照、门槛和未完成RL边界。
- `artifacts/owner_repair_probe_v1/`：generated，owner_repair_probe生成协议、全量清单、执行任务/绑定、真实定位/回答、结果与审计；紧凑证据Git，模型/原图/完整视图NAS。
- `scripts/audit_owner_repair_probe.py`：active，--run独立CPU审计；重新实现人物过滤/NMS、V3像素/token与完整分母评分，核验实际定位/pose和不变哨兵，生成审计与紧凑资源索引。

- `docs/owner_repair_probe_v1_report.md`：active，人物类型修正的实际执行/完整分母结果/独立审计/资源交付；输入results/audit/assembled，记录无答案收益及后续学习实验边界。

- `src/mirrorframe/answer_bandit.py`：active，prepare/train/reload/evaluate/report CLI；冻结来源隔离和固定路由，真实三类回答动作RL及墙钟匹配SFT，输出LoRA/概率奖励/更新/重载/评价，不冒充自由文本或在线工具执行。
- `scripts/run_answer_bandit.py`：active，单GPU工程smoke/重载→正式RL/重载→SFT/重载→三模型评价/报告；有界30秒等待，失败停止，无自动重试。
- `tests/test_answer_bandit.py`：active，unittest；解析类别策略梯度对照autograd、零奖励方差、精确参考KL验证；实模型证据单独采集。
- `docs/answer_bandit_v1_protocol.md`：active，三类动作RL试点前瞻协议；定义受限动作、来源隔离、真实更新与重载、预算控制和未完成在线/目标的边界。
- `artifacts/answer_bandit_v1/`：generated，answer_bandit生成协议、清单、固定路由/公开特征、训练和评价证据、审计与索引；紧凑记录Git，LoRA权重/完整运行/图像/环境NAS。
- `scripts/audit_answer_bandit.py`：active，--run独立CPU审计；重建源图分折/岭路由、输入像素/token/类别概率、采样奖励/优势/损失/时间预算与LoRA权重变化，核对重载及完整评价，输出紧凑证据与资源索引。

- `docs/answer_bandit_v1_report.md`：active，真实LoRA RL/SFT、完整104题结果、独立审计与权重交接；输入training/reload/eval/audit，区分工具收益、RL额外收益失败和待做在线验收。

- `src/mirrorframe/answer_bandit_online.py`：active，prepare/run/report CLI；冻结三模型/完整104题，现场提取路由后实际调用V3、共享同题控制观察并实际回答，输出事件/概率/工具记录/成本/开发收益与复现指标。
- `scripts/run_answer_bandit_online.py`：active，单GPU在线→CPU报告，有界30秒等待，无自动重试；输出UTC-host run及进程终态。
- `tests/test_answer_bandit_online.py`：active，unittest；核验多adapter hash命名隔离与切换后完全冻结，实际权重/数值由在线运行验证。
- `docs/answer_bandit_online_v1_protocol.md`：active，在线开发收益/工程RL入口前瞻协议；区分开发入口与旧RL额外优势失败、实际调用与控制共享、复现与独立泛化。
- `artifacts/answer_bandit_online_v1/`：generated，answer_bandit_online生成冻结输入/模型协议、完整在线原始证据与审计/资源索引；紧凑记录Git，权重/完整图像/环境NAS。
- `scripts/audit_answer_bandit_online.py`：active，--run独立CPU审计；重建现场特征/路由、真实原V3检测/pose/像素、事件顺序与概率/完整源图评分/区间，核验回放一致和开发RL入口，归档实际工具证据。

- `docs/answer_bandit_online_v1_report.md`：active，完整104题真实在线结果及RL开发入口交付；输入原始事件/工具/概率与独立审计，报告有限工具收益、成本、RL无额外优势、资源身份和后续边界。

## 回答RL v2验收续接

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/audit_answer_bandit_v2_recovery.py|--run RUN；保留旧审计，仅兼容固定Init元数据；原始记录→独立核验与recovery_audit.json，不运行模型|active|
|tests/test_answer_bandit_v2_recovery.py|unittest；检查固定Init身份和新epoch哈希严格读取，防止兼容修复放过新权重缺证|active|

### 验收恢复运行与产物

|路径|用途、使用与输入输出|状态|
|---|---|---|
|src/mirrorframe/answer_bandit_v2_recovery.py|prepare/run/online/report；旧已审计记录→补评、新模型冻结、累计预算终评；只读复用旧目录|active|
|src/mirrorframe/answer_bandit_v2_recovery_online.py|recovery online调用；仅将评价状态定位改为显式新路径，其余沿用冻结现场推理|active|
|src/mirrorframe/answer_bandit_v2_recovery_report.py|recovery report调用；沿用v2评分，输出单独恢复报告/页面/资源索引|active|
|docs/answer_bandit_v2_recovery_report.md|恢复报告入口自动生成；对应完整或部分终评实际结果|generated|
|artifacts/answer_bandit_v2_recovery/|prepare冻结旧输入副本和源码身份；run/report生成冻结/结果/审计；与旧失败产物隔离|generated / compact Git|
|artifacts/runs/*answer_bandit_v2_recovery*/|新补评/终评输出，旧完成worker只读符号链接；累计成本包含原运行；完整模型仍在原NAS路径|generated / NAS|

恢复运行存储适配（2026-11-08）：CIFS不支持符号链接，`/root/.cache/spatialframe/answer_bandit_v2_recovery_runs/*/`为服务器本地独立运行目录，历史worker只读链接NAS；新增补评/终评/源码快照在交付时复制到NAS任务专属归档，资源索引记录两处路径和SHA。`artifacts/answer_bandit_v2_recovery/preflight_nas_symlink_failure/`保留模型加载前失败日志，GPU成本0。

## 验收交付审计与SFT后RL替代实验

|路径|用途、使用与输入输出|状态|
|---|---|---|
|scripts/audit_answer_bandit_v2_delivery.py|--run/--artifact-root；真实路径规范化后完整复核旧训练/新终评，输出delivery_audit，不修改冻结runner|active|
|src/mirrorframe/answer_refinement_v1.py|prepare/train/evaluate/online/report入口；固定W起点/数据→一轮精化协议及身份绑定|active|
|src/mirrorframe/answer_refinement_v1_train.py|entry调用；完全复用v2损失/采样/更新/重载，改为每种子W起点与102步日程|active|
|src/mirrorframe/answer_refinement_v1_online.py|entry online调用；Init原路由及实际V3→Init/W/RL/追加SFT十模型三模式2160回答|active|
|src/mirrorframe/answer_refinement_v1_report.py|entry report调用；真实raw→W/RL/追加SFT三种子完整成绩、源图区间和页面|active|
|scripts/run_answer_refinement_v1.py|--output NEW_RUN；四卡控制器/旧成本继承/固定六训练和终评，无追加搜索|active|
|scripts/audit_answer_refinement_v1.py|--run；独立输入/奖励/优势/每种子W权重/102步/现场评分审计|active|
|tests/test_answer_refinement_v1.py|unittest；固定日程、配对样本顺序、沿用损失及真实梯度测试|active|
|docs/answer_refinement_v1_protocol.md|替代假设、固定配置、已暴露评价及成功规则|active|
|docs/answer_refinement_v1_report.md|report生成的实际结果与边界，运行完成后生成|generated|
|artifacts/answer_refinement_v1/|prepare/controller/report/audit生成配置/清单/冻结/完整结果/紧凑raw/页面和审计；compact Git|generated|
|artifacts/runs/*answer_refinement_v1*/|独立真实训练adapter/源码快照/工具观察/完整日志；NAS transfer-required|generated|

## 2026-11-08 回答RL替代方法最终交付

- `docs/answer_refinement_v1_report.md`：generated；由 `python -m mirrorframe.answer_refinement_v1 report --output RUN` 从实际训练/评价raw生成完整成绩与成本。
- `docs/answer_refinement_v1_analysis.md`：active；人工可读的综合验收，输入报告、独立审计、协议，说明平均增益与重复性/直答局限、停止边界。
- `artifacts/answer_refinement_v1/`：generated；上述report、独立audit和浏览器核验生成的紧凑raw、SHA索引、训练记录、结果页面、测试和delivery；完整权重/run在resource_index指定NAS，非普通Git备份。

## 千图数据扩充 pipeline_1k_v1

- `src/mirrorframe/pipeline_1k.py`：active；CLI prepare/verify/report/tools_run/compile_reviews；最新接收与暴露记录→隔离输入/标签/候选、授权下整组助手审核、增量V3与旧观察保存、配对身份及实际观察覆盖核验、逐题可折叠V3页；不训练。
- `scripts/annotation/preannotate_pipeline_1k.py`：active；--packet/--out/--limit；无答案候选图→真实DINO/RTMW预测，当前NAS资源映射，不接受标签。
- `scripts/annotation/propose_pipeline_1k.py`：active；--preannotation/--out/--limit；基础VLM与实际pose→机器语义候选原文、问题、几何及失败；不自动接收。
- `scripts/annotation/render_pipeline_1k_proposals.py`：active；--run；真实候选与图像→叠图、原文审核页和索引，不记录虚构审核。
- `tests/test_pipeline_1k.py`：active；unittest；验证旧train被后续eval/cohort覆盖、pending标签不复用、分层上限与新增训练body分层计数。
- `docs/pipeline_1k_v1_report.md`：active；执行协议、真实状态与边界，输入清点/运行日志和实际审核。
- `data/annotations/pipeline_1k_v1/`：generated；pipeline_1k生成的版本化数据、候选、真实审核记录和资源索引；状态含缺口，未达标不能训练。
- `artifacts/pipeline_1k_v1/`：generated；预标注/机器候选启动与日志、测试、首批视觉图板及两次清点错误留档；preflight不是正式训练输入，完整run由launch定位NAS。

- `scripts/annotation/review_pipeline_1k_sheets.py`：active；--run/--start/--count/--reviewed；原图及真实候选或明确修订→坐标网格视觉核验图板与来源SHA索引；不生成审核决定。
- `artifacts/tool_views/pipeline_1k_v1/inspection/`：generated/NAS；上述脚本生成的实际查看证据，逐项审核记录绑定图片SHA；保留授权、原始候选及助手修订分离。

- `artifacts/pipeline_1k_v1/`审核续接产物：review_authorization引用、group01—59逐项/修正叠图统计、group42_near_duplicate_review裁切重复排除关联、review_revisions旧决定、semantic_full_reviewed_prefix压缩原文前缀、assistant_review_audit_0080/0160/0200/0240/0280/0300/0320/0360/0380/0400/0420/0440/0460/0480/0500/0520/0540/0560/0580/0600/0620/0640/0660/0680/0700/0720/0740/0760/0780/0800/0820/0840/0860/0880/0900/0920/0940/0960/0980/1000/1020/1040/1060/1080/1100/1120/1140/1165哈希及几何核验、distribution_0160/0200/0240/0300/0400/0500/0620/0760/0900分层/库存缺口、review_visual_resources_0160/0200/0240/0280/0300/0320/0360/0380/0400/0420/0440/0460/0480/0500/0520/0540/0560/0580/0600/0620/0640/0660/0680/0700/0720/0740/0760/0780/0800/0820/0840/0860/0880/0900/0920/0940/0960/0980/1000/1020/1040/1060/1080/1100/1120/1140/1165视觉资源SHA、training_reserve_pair_audit_0200备用配对拒收原因、additional_inventory_audit_0200原test库存隔离、semantic_full完整机器原文压缩及哈希、training_only_reserve_audit待核查库存，以及tmux启动记录/冻结源码快照、测试和浏览器证据；generated，紧凑证据Git，后台活动日志与完整run仅NAS。库存不是接受结果。review_inventory_1165记录全部回执的分层库存、配额前剩余/短缺；assistant_review_1165_tests.log为本轮完整测试，review_revisions/group57_*保留前1140快照。

- `artifacts/pipeline_1k_v1/group23_pose_recovery/`：generated；group23_pose_recovery_launch定位独立CPU2真实RTMW补算；source.py为本次执行快照（原图及显式标注裁剪→两条真实pose），run/predictions/manifest绑定来源与SHA；仅标注使用，不是冻结V3输出。原预标注失败保持不变，完整run与补算叠图保留NAS。

- `artifacts/pipeline_1k_v1/group25_pose_recovery/`：generated；原图＋显式标注裁剪＋既有RTMW→492真实姿态；source.py执行快照、run/predictions/manifest来源哈希；仅标注不作V3。group25_pose_recovery_launch定位完整NAS run，已退出。

- `artifacts/pipeline_1k_v1/review_revisions/group26_0512_before_geometry_correction.json`：generated；512固定器误框纠正前的回执与签名，最终手框见当前assistant_reviews；group26_corrected_overlays绑定实际复看图SHA，保留旧决定而不伪造历史。

- `artifacts/pipeline_1k_v1/group27_pose_recovery/`：generated；原图上半身显式裁剪＋既有RTMW→527真实双肩，source.py为执行快照，run/predictions/manifest绑定来源与哈希；group27_pose_recovery_launch定位NAS完整run。仅标注，不是V3；已退出。
- `artifacts/pipeline_1k_v1/review_distribution_0540.json`：generated；冻结候选类别＋审核回执→上肢全部527审完的425有效/102排除及77图缺口，下肢13审核统计；不是工具完成状态。
- `artifacts/pipeline_1k_v1/review_revisions/group27_0523_0525_before_target_correction.json`：generated；523拍面、525空车把误框纠正前的回执/签名，最终几何见当前assistant_reviews及group27_corrected_overlays绑定的实际复看图。

- `artifacts/pipeline_1k_v1/tools_group25_completed.json`、`tools_group25_raw_audit.json`、`tools_group25_console.log`：generated；1390题V3实际原始输出与launch身份→终态、1030可用/360不可用及SHA核验；不是后续1596题完成记录。
- `artifacts/pipeline_1k_v1/tools_group31_launch.json`、`tools_group31_launch_source.py`：generated；1596题输入/监督及冻结源码→tmux补206题的运行身份；源码为只读执行快照，实际runner仍src/mirrorframe/pipeline_1k.py，活动console仅NAS。
- `artifacts/pipeline_1k_v1/browser_0620.json`、`compile_0620_tests.log`：generated；编译后798图/1596题页面、2462图片与363测试验收；启动临时localhost服务已关闭。

- `artifacts/pipeline_1k_v1/tools_group38_completed.json`、`tools_group38_raw_audit.json`、`tools_group38_console.log`、`browser_tools_group38.json`、`browser_tools_group38_initial_check.json`：冻结1832题工具终态、逐项输入身份/run原文核验与更新页面浏览器检查；由tools_run及交付审计生成，输入冻结清单与真实V3记录，输出统计/哈希/失败保留证明；generated，紧凑证据Git，完整run与图片NAS。

- `artifacts/pipeline_1k_v1/compile_0900_audit.json`、`compile_0900_console.log`、`compile_0900_tests.log`、`browser_0900.json`：900张复核编译后的新增训练、旧题/标签不变、配额/精确身份/签名审计和全量测试、页面解码记录；输入当前清单与8b6a340旧清单，输出核验及分层证据；generated，Git。
- `artifacts/pipeline_1k_v1/tools_group45_launch.json`、`tools_group45_launch_source.py`：冻结2064题清单只补232题正式V3的tmux启动身份/源码快照；generated，Git，活动日志及完整run仅NAS。

- `artifacts/pipeline_1k_v1/group47_geometry_revision.json`：931/932真实目标中心近双髋中线导致排除的修订记录；输入初版视觉复核决定、实际几何及叠图，输出旧决定/校验签名与保留叠图SHA，最终决定在assistant_reviews；generated，紧凑记录Git，原图与叠图NAS。

- `artifacts/pipeline_1k_v1/tools_group45_completed.json`、`tools_group45_raw_audit.json`、`tools_group45_console.log`：2064题正式V3终态、冻结输入/问题/记录逐项核对与真实执行日志；generated，Git，完整run及图像NAS。
- `artifacts/pipeline_1k_v1/browser_tools_group45.json`、`browser_tools_group45_first_check.json`：V3完成后现有逐题页筛选、全部唯一图片解码和临时服务关闭记录；generated，Git，输入当前review.html，非尚未编译的新审核页面。

- `artifacts/pipeline_1k_v1/group55_geometry_revision.json`：1088目标在髋中线容差内导致画面侧别unknown的原决定、失败及排除修订；generated，Git，关联修订前后叠图NAS，输入实际视觉框与真实pose，不调整框追求可接受。

- `artifacts/pipeline_1k_v1/group55_target_revision_1082.json`、`assistant_review_audit_1100_pre_target_revision.json`及对应测试快照：1082原题leg误读为foot的排除决定、更正回执及修订前核验；generated，Git，修订前后叠图NAS，最终统计以assistant_review_audit_1100为准。

- `artifacts/pipeline_1k_v1/compile_1165_snapshot.json`：编译前NAS归档位置、逐文件及归档SHA；generated，保留旧正式数据和工具记录。
- `artifacts/pipeline_1k_v1/compile_1165_audit.json`、`distribution_1165.json`：全部审核回执编译后的源图/分层/签名与旧题不变核验；输入为正式清单及63935af旧清单，generated。
- `artifacts/pipeline_1k_v1/browser_1165.json`、`compile_1165_tests.log`：本节点逐题页面卡片、图片及筛选检查与完整unittest，generated。

- `scripts/annotation/audit_pipeline_1k_duplicates.py`：active，全库局部特征裁切/镜像检索；`PYTHONPATH=src python scripts/annotation/audit_pipeline_1k_duplicates.py --out 新run`，输入audit manifest、正式清单及有效回执，输出待视觉复核边/接触表/绑定哈希；不自动修改标签。
- `tests/test_pipeline_duplicate_audit.py`：active，合成裁切/镜像对应、无关图和无纹理拒绝测试；unittest discovery调用，无模型依赖。
- `artifacts/pipeline_1k_v1/duplicates_scan_launch.json`、`duplicates_scan_tests.log`：generated，真实全库检索启动身份和完整测试；完整特征检索run及网格保留NAS，console运行中不当终态。

- `artifacts/pipeline_1k_v1/duplicates_scan_summary.json`、`duplicates_scan_edges.jsonl`：generated，全库局部检索完成摘要及64条几何候选，含原图SHA/当前划分/历史暴露，不等于重复裁决。
- `artifacts/pipeline_1k_v1/duplicates_preliminary_review.jsonl`、`duplicates_scan_resources.json`：generated，13条实际助手初审关系、8张已看接触表SHA及终态；尚未应用隔离，后续裁决须保留此记录。

- `scripts/annotation/compile_pipeline_1k_isolation.py`：active，读duplicates_adjudication_v1及暴露/回执，备份正式文件后应用关联组隔离并编译；保留旧划分，输出source_isolation与应用核验。
- `data/annotations/pipeline_1k_v1/source_isolation.json`：generated，显式关联组、保留/隔离身份及裁决SHA，供编译器/验证器/页面读取；不更改原标签。
- `artifacts/pipeline_1k_v1/duplicates_adjudication_v1.jsonl`：助手实际视觉裁决，64边/14关联边，原图片SHA绑定，非人工审核。
- `artifacts/pipeline_1k_v1/isolation_snapshot.json`、`isolation_applied.json`、`isolation_integrity_audit.json`、`isolation_tests.log`、`browser_isolation.json`：generated，旧NAS快照/逐文件哈希、移除补位、旧题与划分不变/幂等检查、完整unittest和逐题页面验收。

- `scripts/annotation/acquire_pipeline_1k_sources.py`：active，固定10主题Commons元数据与原图获取入口；原图端限流后当前任务已停止，旧输出保留，不盲目重跑。
- `scripts/annotation/acquire_pipeline_1k_thumbnails.py`：active，读取已冻结v1队列，API返回960px标准未标记图片，验证原始SHA1/实际尺寸/哈希；遇429停止，独立输出v2。
- `tests/test_pipeline_source_acquisition.py`：active，许可/作者必须存在、媒体格式与官方主机检查；unittest discovery。
- `data/annotations/pipeline_1k_sources_v1/`：generated，冻结227候选及逐图作者/许可/API原文，原图下载失败和成功记录；images仅NAS，未接收标注。
- `data/annotations/pipeline_1k_sources_v2/`：generated，960px获取配置、逐图版本/下载/失败与图片；图片仅NAS，获取结束后提交紧凑元数据，运行中不当交付完成。
- `artifacts/pipeline_1k_v1/source_acquisition_launch.json`、`source_thumbnails_launch.json`、`source_acquisition_status.json`、`source_acquisition_tests.log`、`source_thumbnails_tests.log`、`source_thumbnail_smoke.json`：generated，真实进程/协议、检查时数量、完整测试与首12图实际助手观察（未验收）；运行console和首图网格仅NAS。

- `scripts/annotation/preannotate_pipeline_1k_external.py`：active，读独立图片目录与盲包，逐图验SHA后复用冻结DINO/RTMW入口；输出真实预测与路径适配来源，不修改旧runner。
- `artifacts/pipeline_1k_v1/source_screening_01/`：generated/助手审核记录，前40下载图、5张网格哈希、有效性筛查、22题盲包、真实预标注压缩raw/配置/身份核验/完整测试；页图仅NAS，accepted=0。
- `artifacts/pipeline_1k_v1/external_preannotation01_launch.json`：generated，22张真实预标注的tmux/主机/命令/run身份，原始完整run仅NAS。

- `data/annotations/pipeline_1k_sources_v2/review_batch01/`：助手逐图审核资产，22回执、20有效/2排除、双参考系问题、几何、seed20项及尾组抽检、签名；来源隔离待完成，accepted=false，不是正式训练清单。
- `artifacts/pipeline_1k_v1/source_screening_01/pose_review_resources.json`、`review_tests.log`：generated，真实姿态网格/细节/修正叠图已查看资源SHA及标签阶段完整测试；pose_review图片仅NAS。
- `artifacts/pipeline_1k_v1/source_download_audit.json`：generated，160成功图的原始版本/元数据/尺寸/解码/SHA核验与9失败统计；对应v2最终downloads/summary，非标签验收。

- `artifacts/pipeline_1k_v1/source_screening_02/`、`source_screening_03/`、`source_screening_04/`：generated/助手筛查资产，冻结成功图41—160、21张实际查看网格及SHA（图片NAS）、逐图筛查理由、44盲题与真实预标注压缩raw/launch/身份核验；04/tests.log为本阶段完整测试。预标注复用preannotate_pipeline_1k_external.py，标签待审，accepted=0。

- `data/annotations/pipeline_1k_sources_v2/review_batch02/`：助手标注资产，第二批14逐张回执/配对题/框/真实关节点、抽检计划与签名、状态及身份核验；14有效未编译，来源隔离待完成。
- `artifacts/pipeline_1k_v1/source_screening_02/pose_review_resources.json`、`review_tests.log`：generated，5姿态网格/1细节图/4修正叠图实际查看SHA和完整测试；pose_review图仅NAS。

- `data/annotations/pipeline_1k_sources_v2/review_batch03/`：助手审核资产，17逐图回执、15有效/2排除、身体与画面题/框/真实关节点及修订、尾组抽检与签名、状态和身份/几何核验；来源待隔离，不是正式训练清单。
- `artifacts/pipeline_1k_v1/source_screening_03/pose_review_resources.json`、`review_tests.log`：generated，6姿态网格/5修正叠图/1再次修订图实际查看SHA及完整测试；图片仅NAS。

- `data/annotations/pipeline_1k_sources_v2/review_batch04/`、`review_inventory.json`：助手审核资产，第四批13回执/11有效2排除、原问题与几何修订/排除依据、抽检与签名，以及全部66标签库存60有效6排除；来源待隔离，非正式训练数据。
- `artifacts/pipeline_1k_v1/source_screening_04/pose_review_resources.json`、`review_tests.log`：generated，5姿态网格/4修正叠图/2细节图实际查看SHA及完整测试；图片仅NAS。

- `scripts/annotation/audit_pipeline_1k_external_duplicates.py`：active，新来源全库裁切/镜像审计，`PYTHONPATH=src python scripts/annotation/audit_pipeline_1k_external_duplicates.py --out 新run`；输入旧audit manifest、新来源downloads、正式输入及exposure；复用旧几何匹配，输出实际哈希核验、检索边和视觉复核接触表，不自动接收来源。
- `artifacts/pipeline_1k_v1/external_duplicates_*`：generated，以上入口生成的launch、compact config/summary/edges、369测试日志；助手逐对adjudication_v1.jsonl、review_summary与resources绑定6张实际查看接触表及源码/清单SHA。完整run/图片在NAS `artifacts/runs/20261108T175255Z_pengxingchen-91_pipeline_1k_external_duplicates/`，逐对判定不等于已执行划分隔离。
- `artifacts/pipeline_1k_v1/external_exact_hash_audit.json`：generated，5630实际文件哈希已由完成的扫描核验；无字节相同文件不代表无视觉重复，绑定run summary。
- `artifacts/pipeline_1k_v1/external_source_relation_queue.jsonl`：generated，43首筛来源关联待审项，汇总既有来源页/作者/日期/类别和原理由；不是最终拒收或独立性证明，供下一来源分组使用。

- `data/annotations/pipeline_1k_sources_v2/source_isolation_v1.json`：active/derived，160新来源组件、同日/人物/事件cohort约束、58已验标签有效代表和2关联备用；输入外部检索判定、逐张来源复核、冻结rank及既有标签。供新来源编译器读取，尚未改变正式清单；cohort仅可train，不将来源审核冒充标签接收。
- `artifacts/pipeline_1k_v1/external_source_review/`：generated/助手来源审核，73图packet、10张实际查看网格哈希resources、source_adjudications逐图理由、43项resolved_queue、summary、integrity_audit及完整tests.log；网格图片只在NAS。输入保存的Commons元数据和原图、此前检索关系；9项仍需标签审核，原hold记录保留历史。

- `scripts/annotation/compile_pipeline_1k_external.py`：active，外部已审来源增量编译入口；`PYTHONPATH=src python scripts/annotation/compile_pipeline_1k_external.py`，输入外部隔离/组签名/标签/实际图片，快照原正式目录后按剩余训练配额追加，不重建旧划分；复用页面并适配新图路径，输出审计/状态/资源索引，不运行工具或模型。
- `tests/test_pipeline_external_compile.py`：active，验证冻结rank/配额/续接及图像、几何、来源错误拒绝；unittest发现执行，无模型计算。
- `data/annotations/pipeline_1k_v1/external_resources.jsonl`：generated/active，51新接收图的真实路径与SHA、来源页和元数据SHA、标签签名、组件/cohort；由外部编译器生成，模型输入另在inputs.jsonl，不读取审核几何。
- `artifacts/pipeline_1k_v1/external_compile_*`：generated，首次编译结果、NAS旧正式快照索引/实际源码哈希、独立归档复算、371完整测试及浏览器核验。run为`artifacts/runs/20261108T180918Z_pengxingchen-91_pipeline_1k_external_compile/`，完整快照及实际源码NAS保留，页面截图仅NAS。报告只验收实际970/100/200部分资产，工具待补490题。

- `scripts/annotation/acquire_pipeline_1k_remaining.py`：active，按原冻结顺序仅获取旧下载清单未尝试项；`PYTHONPATH=src python scripts/annotation/acquire_pipeline_1k_remaining.py --out 新目录`，复用thumbnail get，输入冻结候选/旧成功与失败，输出独立队列/原始元数据/真实图像/失败/终态，不重试旧项、不标接收。
- `tests/test_pipeline_remaining_sources.py`：active，验证成功和失败均不重试、冻结顺序不改变，无网络测试，unittest发现执行。
- `data/annotations/pipeline_1k_sources_v3/`：generated，新58冻结候选、config/runner_source快照、逐文件API metadata、downloads及summary；54成功/4尺寸失败。完整images仅NAS，紧凑记录Git；由remaining入口生成，accepted=0，尚非训练清单。
- `artifacts/pipeline_1k_v1/remaining_sources_*`：generated，tmux/主机/run身份、独立解码/哈希/许可来源/旧队列隔离审计及完整测试；console日志仅运行记录，未替代summary。原227队列已耗尽。
- `artifacts/pipeline_1k_v1/remaining_source_screening/`：generated/助手首筛，54成功图packet、7接触表哈希resources、逐项visual_screening理由、16无标签blind_preannotation_packet和summary；图片NAS，预标注尚未运行，21来源关系待核验。

- `artifacts/pipeline_1k_v1/remaining_source_screening/`新增`launch.json`、`preannotation_run.json`、`preannotation_status.json`、`path_adapter.json`、`predictions.jsonl.gz`、`preannotation_audit.json`：generated，16盲题真实DINO/RTMW输出、权重/参数/输入身份；run为20261108T182312Z_pengxingchen-91_pipeline_1k_remaining_preannotation。`pose_review_resources.json`绑定6张实际查看预览，`preliminary_visual_flags.jsonl`列疑点，尚非最终标签。
- `artifacts/pipeline_1k_v1/recovered_source_preannotation/`：generated，9恢复来源的盲题、launch、相同真实预标注资产/压缩raw/审计、3张实际查看预览SHA及初步疑点、完整tests.log；run为20261108T182357Z_pengxingchen-91_pipeline_1k_recovered_preannotation。由preannotate_pipeline_1k_external.py读取v2/images生成，全部未接收，预览图片/完整run仅NAS。

- `data/annotations/pipeline_1k_sources_v2/review_batch05/`：generated/助手审核，恢复9图的逐张决定、原问题及修订、几何/侧别、seed20260920抽检计划与全组签名回执、状态和哈希核验；6有效3排除，尚待新版来源隔离。输入为recovered_source_preannotation真实raw与原图，非模型训练输入。
- `artifacts/pipeline_1k_v1/recovered_source_preannotation/review_tests.log`：generated，本次标签交付完整unittest结果；`pose_review/corrected_*.jpg`和局部图仅NAS保留，回执绑定实际查看叠图SHA。
- `data/annotations/pipeline_1k_sources_v2/review_inventory.json`：generated，汇总batch01—05的75审核/66有效/9排除，标签库存不等于正式接收量；正式成员以pipeline_1k_v1清单为准。

- `data/annotations/pipeline_1k_sources_v3/review_batch01/`：generated/助手审核，16候选原图和真实pose核验后的配对题、几何/侧别、排除理由、seed20260920计划、全组回执签名和完整性审计；13有效（左11右2）/3排除，来源隔离待完成，不能直接作正式训练输入。
- `data/annotations/pipeline_1k_sources_v3/review_inventory.json`：generated，本批16逐图审核状态汇总；区别于54下载图首筛以及正式接收数量。
- `artifacts/pipeline_1k_v1/remaining_source_screening/review_tests.log`：generated，本次标签交付完整unittest结果；`pose_review/corrected_01.jpg`至`corrected_04.jpg`为实际查看修正叠图，仅NAS保留，其SHA绑定于审核回执。输入真实原图和审核框点，渲染不构成新证据。

- `scripts/annotation/audit_pipeline_1k_remaining_duplicates.py`：active，独立v3去重检索入口；`PYTHONPATH=src python scripts/annotation/audit_pipeline_1k_remaining_duplicates.py --out 新RUN`。输入5470历史图、160 v2和54 v3成功源图，54 v3为查询；复用旧SIFT/几何匹配，真实哈希核验、直图/镜像检索，输出候选关系与查看图，不自动判重复或接收。
- `artifacts/pipeline_1k_v1/remaining_duplicates_*`：generated，当前去重run的启动身份、终态审计、紧凑候选/助手判定与测试；完整inventory/source/helper/查看图在launch指向的NAS run，console仅运行日志。
- `artifacts/pipeline_1k_v1/remaining_source_relations/`：generated/助手来源核验，21待定来源与旧参考图的实际视觉及日期/来源记录，`source_adjudications.jsonl`和`summary.json`为紧凑交付；初始/修订参考对照与图片留NAS。21关联组件链接不等于21近重复或21已接收标签，供后续来源图合并；没有改写旧来源隔离。

- `scripts/annotation/merge_pipeline_1k_sources.py`：active，一次生成v2/v3统一来源隔离；读取旧组件/已查看链接/签名标签，按冻结rank选择有效代表，拒绝未知链接、已有代表冲突；输出v3/source_isolation_v2，不写正式输入。重复运行仅允许完全相同结果，编译后状态已变化时不得覆盖冻结图。
- `scripts/annotation/compile_pipeline_1k_remaining.py`：active，多外部批次独立编译入口；`PYTHONPATH=src python scripts/annotation/compile_pipeline_1k_remaining.py`，读取绑定来源图及v2/v3资源/标签，校验后NAS归档、仅追加配额、复用验证和页面。正式输出pipeline_1k_v1，旧runner不改，不执行工具/训练。
- `tests/test_pipeline_source_merge.py`：active，验证传递关系、冻结rank而非偏好侧别选代表、已有代表冲突和未知节点拒绝；unittest，无模型。
- `data/annotations/pipeline_1k_sources_v3/source_isolation_v2.json`：generated/冻结，214来源的统一组件/cohort、75有效代表/4备用、绑定输入哈希；由merge入口生成，供remaining编译器使用，非模型输入。
- `artifacts/pipeline_1k_v1/remaining_compile_*`：generated，实际编译、独立归档复算、浏览器页面核验和完整测试；截图仅NAS。run为20261108T184946Z_pengxingchen-91_pipeline_1k_remaining_compile，保存旧正式tar/source/snapshot；新增12左图，正式982/100/200，V3待补514题。
- `artifacts/pipeline_1k_v1/source_merge_initial_snapshot.json`：generated/历史，来源图首次生成后补充绑定冻结来源元数据之前的未编译快照；仅NAS保留，当前权威图为v3/source_isolation_v2.json。

- `scripts/annotation/acquire_pipeline_1k_topup.py`：active，补缺第二冻结队列获取入口；`PYTHONPATH=src python scripts/annotation/acquire_pipeline_1k_topup.py --out 新目录`，六固定主题、许可筛选、排除旧来源ID、seed排序，复用标准960px下载器和许可检查，成功80后停止，429立即停止；不支持覆盖/重跑现有目录。输入旧冻结队列/下载哈希，输出元数据/图片/真实失败，不生成标签。
- `data/annotations/pipeline_1k_sources_v4/`：generated，135冻结候选rank228—362、6搜索原响应、许可/作者、config/源码快照、91尝试逐项thumbnail元数据、downloads和summary；80成功11尺寸失败，完整images只留NAS，紧凑记录Git。后44未尝试，所有候选未接收。
- `artifacts/pipeline_1k_v1/topup_sources_*`：generated，获取run/tmux/主机身份、独立哈希/版本/尺寸/许可及冻结顺序审计、完整unittest；console是运行记录，不替代summary，PID已退出。
- `artifacts/pipeline_1k_v1/topup_screening_01/`和`topup_screening_02/`：generated/助手首筛，每批20成功下载快照、5实际查看表SHA、逐项状态和不含答案的盲预标注包/summary；图片仅NAS。前40累计14预标注候选/19排除/7关联待审；预标注已纳入后续topup_preannotation，标签未接收。
- `artifacts/pipeline_1k_v1/topup_screening_audit.json`：generated，前40身份唯一性、原图/查看图哈希及14模型输入字段白名单的独立核验，非标签质量验收。

- `artifacts/pipeline_1k_v1/topup_screening_03/`和`topup_screening_04/`：generated/助手首筛，后40成功图快照、10实际查看图SHA、逐项回执及6题盲包；合计6待预标注/22排除/12来源关联待审，图片留NAS。无人工确认或正式标签。
- `artifacts/pipeline_1k_v1/topup_screening_all_audit.json`：generated，全部80首筛/20查看表和20盲题的身份、哈希及模型输入白名单核验；保留原前40审计。
- `artifacts/pipeline_1k_v1/topup_preannotation/`：generated，20盲题、启动/主机/run/path_adapter身份、真实raw gzip、终态、独立核验及完整测试；console仅NAS。由preannotate_pipeline_1k_external.py读取v4原图、冻结DINO/RTMW生成，不是已验收标签。完整run/source在launch指向NAS目录，后续逐图助手核验使用此raw，不重复推理。

- `data/annotations/pipeline_1k_sources_v4/review_batch01/`：generated/助手标签审核，20真实预标注候选的17有效（左15/右2）和3排除；含原问题、配对题、真实关节/助手框、seed抽检计划、全组审核签名及原图/raw/叠图哈希。供后续版本化来源隔离和编译使用，当前accepted=false，非人工独立证据。
- `artifacts/pipeline_1k_v1/topup_preannotation/pose_review_resources.json`：generated，7张原图/实际姿态查看表的路径/SHA/已查看状态；`pose_review/`保存这些表及5初始/2修订审核叠图，仅NAS，最终图SHA绑定于review_batch01回执。渲染不构成新证据。
- `artifacts/pipeline_1k_v1/topup_preannotation/review_tests.log`：generated，本次20候选标签阶段交付完整unittest结果；不同于预标注阶段tests.log。

- `scripts/annotation/audit_pipeline_1k_topup_duplicates.py`：active，v4独立近重复检索入口，`PYTHONPATH=src python scripts/annotation/audit_pipeline_1k_topup_duplicates.py --out 新RUN`；输入历史5470及v2/v3/v4成功来源，80 v4直图/镜像查询，复用原features/geometric_match，输出真实库存/hash/config/raw候选和查看表，不改标签/划分。
- `artifacts/pipeline_1k_v1/topup_duplicates_*`：generated，真实run启动、34候选、逐对助手决定、独立run/查看审计及完整测试；完整inventory/source/helper/查看图在launch指向NAS，console仅NAS。17卡片模板误匹配不作近重复；近似检索不证明独立性。
- `artifacts/pipeline_1k_v1/topup_source_relations/`：generated/助手来源核验，原19待定+5额外关系共24决定、原始日期/描述/文件SHA和7实际查看图哈希；区别component（代表去重）、cohort（仅同集合）及不关联，供下一版本来源图使用，尚未正式编译。对照图片仅NAS，pending_pairs为当时待审快照，权威结论在adjudications。

- `data/annotations/pipeline_1k_sources_v4/review_batch02/`：generated/助手标签审核，恢复5候选全部有效（左3/右2），包含原问题/中文配对题、真实姿态保留点、助手框、原图与叠图SHA、seed尾组计划、全组签名和完整性审计；待来源合并/编译，非人工独立证据。
- `artifacts/pipeline_1k_v1/topup_recovered_preannotation/`：generated/已完成机器与标签阶段，先前5队列和盲包不变；新增launch/run/path_adapter、真实preannotation_status、raw gzip、完整性审计、2姿态查看表索引和review_tests.log。status分别保留初始prepared_state和当前阶段，不代表正式数据接收。完整run/source及pose_review的原始/修正图片仅NAS，SHA绑定于回执；下一直接用于来源合并，不重跑推理。

- `artifacts/pipeline_1k_v1/tool_completion/formal_{status,publication,cost}.json`、`formal_raw.jsonl.gz`、`publication_audit.json`、`delivery_tests.log`：generated/最终工具交付证据；complete_pipeline_1k_tools.py生成550题真实raw并发布，独立复算2600当前题/14过时/旧前缀、成本和完整测试。完整run与PNG留NAS，compressed raw可解压复核。
- `artifacts/pipeline_1k_v1/delivery_browser.json`、`delivery_page.png`：generated/最终页面检查，浏览器读取review.html核对1300正式卡、81外部图实际加载、3954图片路径及筛选；临时localhost服务关闭，截图仅NAS。

- `src/mirrorframe/vlm_review_api.py`：active，本地.env配置的API图像审核客户端，供pilot_tool_repair_v4调用；只发送像素/当前问题，保留原始响应、用量、真实模型与错误，严格校验结构/框，密钥脱敏，输出不自动接收。
- `scripts/annotation/pilot_tool_repair_v4.py`：active，prepare/run/report入口；清点774失败并固定24张训练源图48题API盲审，报告与旧助手标签的一致性；禁止混入dev/final或覆盖正式标签/工具。
- `tests/test_vlm_review_api.py`：active，测试API消息输入隔离、uncertain和非法/NaN框及置信度拒绝，无网络。
- `docs/tool_repair_v4_plan.md`：active，用户授权的V4修复与API标注审核阶段计划；明确失败分布、训练开发/冻结全量恢复、真实性、离线审核及停止边界。
- `artifacts/tool_repair_v4_pilot/`：generated，固定packet/selection/failures、config/prompt、训练查询诊断、首次截断失败记录、run指针、真实API raw/比较/报告及测试；来源完整run在artifacts/runs的UTC/host目录，密钥不入库。

- `docs/tool_repair_v4_pilot_report.md`：active，774题失败清点和24图48题真实API审核小试结论、失败/成本/证据边界与下一步；不代表V4已修复。

- `src/mirrorframe/tool_recovery_v4.py`：active实验实现，run_tool_recovery_v4调用；问题限定的API检测计划、真实DINO/RTMW有限回退与离线API图像审核；不读监督，无人工证据声明，尚不适合全量冻结。
- `scripts/annotation/run_tool_recovery_v4.py`：active，prepare/translate/tools/audit/report；固定48训练题与版本化run绑定、单GPU检查、逐题raw及报告，禁止隐式覆盖续跑。
- `tests/test_tool_recovery_v4.py`：active，检查计划字段/否定/方向隔离、真实检测返回几何和有限姿态重试、歧义拒绝。
- `docs/tool_recovery_v4_smoke_report.md`：active，本轮真实恢复、API质量审核、失败、成本、核验与下一阶段说明。
- `artifacts/tool_recovery_v4_smoke/`：generated，runner产生raw/身份/成本，export_snapshot.py.txt记录导出过程，含gzip原始记录、48题页面、独立复算、浏览器检查和385测试；完整run/PNG位于resources.json索引的NAS路径，不入普通Git。

- `src/mirrorframe/tool_recovery_v5.py`：active，真实DINO/RTMW候选、公开问题部位解析、匿名候选图、API选择及真实几何编译；由全量恢复runner调用，不读gold。
- `scripts/annotation/recover_pipeline_tools.py`：active，prepare/candidates/select/render/audit/report/publish；固定38训练小试或全部774队列，API四并发、完整失败记录、独立新观察集，不改V3。
- `scripts/annotation/report_tool_recovery_v5.py`：active，读取完整run并独立重算候选几何/分母/发布，生成raw压缩/索引/逐题HTML；原图与派生图留NAS。
- `tests/test_tool_recovery_v5.py`：active，候选真实点约束、输入无路径/答案、API只能选实际ID、缺姿态失败与2600题发布/1826旧成功不变。
- `docs/tool_recovery_v5_protocol.md`：active，774题持续修复冻结流程、API质量控制成本、资源和全量验收标准。

- `src/mirrorframe/api_grounding_recovery.py`：active，V6新的原图/当前问题API定位请求与规范坐标校验；返回机器预测，独立于旧审核，不补造关键点。
- `scripts/annotation/recover_pipeline_tools_api.py`：active，V6 API定位＋真实RTMW CPU＋API质量检查，全量774冻结/发布入口；无GPU，无DINO CPU长推理；复用V5 IO与检查。
- `tests/test_api_grounding_recovery.py`：active，API定位框有限值/范围/顺序、禁止身份字段、输入无文件名/审核和显式后端来源测试。
- `scripts/annotation/report_tool_recovery_v5.py`同时审计V6：逐条校对API预测坐标与实际框、CPU姿态及新观察发布；不把API通过当人工证据。

- `src/mirrorframe/api_pose_recovery.py`：active，V7真实姿态候选编译，显式后端来源；API目标框不能进入工具几何。
- `scripts/annotation/recover_pipeline_tools_api_pose.py`：active，当前全量V7入口，API主体预测＋CPU RTMW实际候选＋API选择/检查；严格API响应复用及独立物理成本。
- `artifacts/tool_recovery_v5/smoke/`：generated，V5完成38题真实候选小试raw gzip、身份、统计、几何审计和页面检查；未作全量发布。
- `artifacts/tool_recovery_v7/`：generated/当前任务证据；V6拒绝方案和Codex实际误框检查、V7固定8题smoke及独立重建、V5无GPU/V6加载失败归档、394测试；完整run/图留NAS，full目录在全量完成后生成。

- `scripts/annotation/prepare_tool_recovery_final_check.py`：active，完成全量后按预冻结39组抽样生成原图/标记/局部三列对照与pending检查清单；不自动判正确、不读标签、不修改API决定。
- `artifacts/tool_recovery_v7/final_check_plan.json`：generated/已冻结，seed20260920，每连续20题抽1题及尾组，39组覆盖774题；最终抽查发现接受错误则扩查该组，计划生成不代表已审查。

- `scripts/annotation/summarize_tool_recovery_delivery.py`：active，完成全量后从raw重算774结果、失败阶段/旧原因/分层/部位，以及物理API请求、复用和缺失usage；不估造账单、不更改决定。

- `scripts/annotation/repair_tool_recovery_technical_failures.py`：active，完整V7之后唯一一次技术补偿；API错误资格、1000像素主体坐标适配、真实RTMW目标、一次组件重试、独立新观察发布；不重试语义负结果。
- `scripts/annotation/audit_tool_recovery_completion.py`：active，独立核对技术补偿资格/实际几何/坐标映射/调用和完整2600条发布，导出原始压缩记录及774题有效结果页。
- `tests/test_tool_recovery_completion.py`：active，技术错误资格与语义拒绝隔离、方形画布映射和越界拒绝、保留全部原成功的发布测试。

- `scripts/annotation/finalize_tool_recovery_v7.py`：active，tmux中核验现有V7任务句柄，结束后顺序执行独立导出、唯一技术补偿、完整发布审计及待审对照图；失败即停，不重启原任务、不宣称目标完成。
- `artifacts/tool_recovery_v7/operations/`、`artifacts/tool_recovery_v7/operations_v2/`：generated，自动收尾控制器源码/哈希、事件、实际补偿run指针和阶段状态；最终仍需Codex视觉核查与交付。

- `scripts/annotation/restore_tool_recovery_raw.py`：active，重建NUL损坏的渲染记录，仅当整文件匹配原始SHA时恢复；输入原候选/选择/视图，输出损坏备份与恢复证明，不调用API。
- `artifacts/tool_recovery_v7/integrity_recovery/`：generated，原损坏JSONL gzip、原失败状态、逐字节恢复证明与仅report/publish续接日志；完整原run保留。
- `artifacts/tool_recovery_v7/operations_v3/`：generated，恢复原始字节后重新启动的收尾controller，来源快照/配置、事件和补偿run指针；operations及operations_v2保留失败状态。

- `scripts/annotation/prepare_tool_recovery_group_review.py`：active，发现固定抽样错误后生成指定20题整组原图/标记/局部图与pending记录；不调用API、不自动批准。
- `artifacts/tool_recovery_v7/base_visual_check/`：generated，冻结39样本首轮对照图与Codex实际检查记录；补偿后按图像/观察身份复用或重查，不冒充最终验收。
- `artifacts/tool_recovery_v7/group31_visual_check/`：generated，抽查发现错误后的整组20题扩查证据，3条明确错误待最终撤回，保留助手来源。

- `scripts/annotation/publish_tool_recovery_reviewed.py`：active，核对冻结抽样/扩查与最终图像身份后发布独立reviewed数据和774题页面；错目标只撤回观察，不改标签/原成功。
- `tests/test_tool_recovery_visual_publish.py`：active，验证撤回保留标签、其他记录和原成功保护，无模型调用。
- `data/annotations/pipeline_1k_tool_recovery_v7_reviewed/`、`artifacts/tool_recovery_v7/reviewed/`：generated，最终助手抽查后的工具清单、审计、真实检查与页面；由publish_tool_recovery_reviewed.py生成，只有完成发布才可采用。

- `docs/tool_recovery_v7_report.md`：active，774全量修复最终中文报告，方法、数量、抽查撤回、失败/成本和NAS/Git资源边界。
- `artifacts/tool_recovery_v7/full/`、`completed/`、`final_check/`：generated，首轮与技术补偿全量压缩raw、独立几何审计、最终抽查对照及变化样本实际复核；由收尾controller生成。
- `data/annotations/pipeline_1k_tool_recovery_v7_api_pose/`、`data/annotations/pipeline_1k_tool_recovery_v7_completed/`：generated，修复与补偿历史发布版本，仅manifest入Git；最终采用reviewed，完整观察NAS保留。

- `artifacts/tool_recovery_v7/delivery_resource_index.json`、`process_exit_check.json`：generated，最终紧凑证据/页面及NAS图片哈希与存储边界、本任务进程结束核验。

- `reports/导师进度汇报_20261111.md`：active，面向导师的精简进度汇报，保留用户精简后的SFT/Agent/RL流程结果，后续计划更新为全量数据标注与统一主干实验；交付副本位于用户指定的`/root/nas/spatialframe/reports/root/nas/spatialframe/reports/`。

- `scripts/annotation/recover_remaining_tools_v8.py`：active，准备271残余失败并运行GPU候选/API选择/实际渲染/审核/报告，冻结父清单和源码，不直接publish。
- `docs/tool_recovery_v8_protocol.md`：active，资源恢复后的剩余271观察修复协议、单GPU与固定抽查规则。
- `artifacts/tool_recovery_v8/`：generated，V8启动/协议索引、测试与最终紧凑证据；实际图像/run仍在NAS的artifacts/runs。

- `scripts/annotation/audit_remaining_tools_v8.py`：active，独立复算V8各阶段哈希/候选几何/审核判定，导出压缩raw、全部逐题页、冻结抽样待审图；不调用API或自动publish。

- `scripts/annotation/publish_remaining_tools_v8.py`：active，检查V8全阶段/实际抽样及错误组签名，独立发布全2600观察，逐条保留旧2329成功，不改输入/监督；输入run/review，输出新数据manifest、压缩观察及分层计数。

- `docs/tool_recovery_v8_report.md`：active；V8实际修复、撤回、成本、验收和后续边界，输入真实raw/最终清单，输出中文结论。
- `data/annotations/pipeline_1k_tool_recovery_v8_final/`：active generated；由publish_remaining_tools_v8.py以final_qc检查发布，manifest绑定2600题最终观察（2494可用）。完整观察NAS，压缩副本artifacts/tool_recovery_v8/final_qc/final_observations.jsonl.gz。
- `data/annotations/pipeline_1k_tool_recovery_v8_reviewed/`：archive generated；167初审通过中间发布，已被v8_final替代，保留审计。
- `artifacts/tool_recovery_v8/final_qc/`：active generated；最终33助手检查、撤回2条、整数复算、清单及逐题页面，输入full真实raw/视图；group11_qc图片NAS保存。

- `src/mirrorframe/pipeline_full.py`：active；全库存人物配对/动物原题API标注、独立审核、恢复、真实观察及受检发布库；由pipeline_full CLI调用，输入冻结清单和.env，输出分项raw/provisional/review。
- `scripts/annotation/pipeline_full.py`：active；prepare/new-run/controller及分阶段命令，tmux可断线执行；只生成数据，不训练。
- `scripts/annotation/audit_full_inventory.py`：active；真实图片身份与保守镜像/近重复候选扫描，输出审计、指纹、训练隔离候选，不修改历史划分。
- `tests/test_pipeline_full.py`：active；原题四类映射、隐藏目标、标签隔离、有限重试、缓存恢复及独占写入测试；mock API，无实际费用。
- `docs/pipeline_full_v1_protocol.md`：active；用户授权全库存标注、人物/动物标准、API优先、实际抽检、tmux与停止边界。
- `data/annotations/pipeline_full_v1/`：generated；由pipeline_full prepare编译库存/别名/模型公开队列及单独旧答案；正式接收需实际review receipts，保留历史数据不覆盖。
- `artifacts/pipeline_full_v1/`：generated；启动索引、smoke、库存审计、测试及交付报告；完整raw及图片在索引指定的NAS run目录。

- `docs/pipeline_full_v1_handoff.md`：active；tmux状态、故障恢复与最终验收操作；读取full_launch/run状态，不执行训练。

- `artifacts/pipeline_full_v1/repair_v2/coordinate_launch.json`：173项冻结坐标盲核的真实tmux/进程/run交接记录；输入为已准备队列，输出位于独立NAS run；generated，运行中不代表验收。

- `artifacts/pipeline_full_v1/repair_v2/human_completion_audit.json`：888项人物工具结果独立核验汇总；输入为API run队列/结果/图片/审核，输出计数及失败分类；generated，最终视觉验收未完成。

- `artifacts/pipeline_full_v1/repair_v2/coordinate_completion_audit.json`：generated，173项盲核完成核验记录；输入冻结队列、源码、图片及逐项annotation，输出身份/哈希/数量核验，非视觉最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch171_*`：生成记录；人物11组剩余10图助手视觉核查，输入冻结图像/标签及其哈希，输出逐项结果与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch172_*`：生成记录；动物67组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch173_*`：生成记录；动物68组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch174_*`：生成记录；动物69组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/retry_v2_completion_audit.json`：生成审计；201项盲核终态、逐项标签哈希及进程退出证据，非视觉最终接收。
- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/retry_v3_launch.json`：生成运行索引；627项冻结队列tmux启动身份，实时状态读取对应run。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch175_*`：生成记录；动物70组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch176_*`：生成记录；动物73组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch177_*`：生成记录；动物74组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch178_*`：生成记录；动物75组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch179_*`：生成记录；动物76组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch180_*`：生成记录；动物77组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch181_*`：生成记录；动物79组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch182_*`：生成记录；动物80组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch183_*`：生成记录；动物82组剩余19图助手视觉核查，输入冻结图像/标签及哈希，输出逐项问题与计数，非最终接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch184_labels.jsonl`、`batch184_summary.json`：生成记录，动物83组19张全帧助手复核及计数；输入绑定原图和旧标签哈希，供修订与最终验收使用，不代表接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch185_labels.jsonl`、`batch185_summary.json`：生成记录，动物86组19张全帧助手复核及计数；输入绑定原图和旧标签哈希，供修订与最终验收使用，不代表接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch186_labels.jsonl`、`batch186_summary.json`：生成记录，动物88组19张全帧助手复核及计数；输入绑定原图和旧标签哈希，供修订与最终验收使用，不代表接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch187_labels.jsonl`、`batch187_summary.json`：生成记录，动物89组19张全帧助手复核及计数；输入绑定原图和旧标签哈希，供修订与最终验收使用，不代表接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch188_labels.jsonl`、`batch188_summary.json`：生成记录，动物90组19张全帧助手复核及计数；输入绑定原图和旧标签哈希，供修订与最终验收使用，不代表接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch189_labels.jsonl`、`batch189_summary.json`：生成记录，动物93组17张全帧助手复核及计数；输入绑定原图和旧标签哈希，供修订与最终验收使用，不代表接收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/batch149_189_retry_*`：生成资产，549条扩查记录的409项去重盲核队列、来源绑定、处置和冻结计划；供verify_full_coordinate_labels.py prepare/run读取，排除既有队列，不向API提供审核答案。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/generated1_retry_*`：生成资产，1项既有API生成问题的冻结队列、来源及计划；供独立盲核，不含监督答案，不计原题成绩。
- `artifacts/runs/20261117T113726Z_pengxingchen-91_assistant_review_retry_v4/`及`artifacts/runs/20261117T113800Z_pengxingchen-91_generated_question_retry_v2/`：生成运行目录；冻结409原题及1既有生成题的盲核输入、逐项raw、终态和完成审计。前者360暂定/49未解决，后者1未解决；均非最终接收且未训练。

- `artifacts/pipeline_full_v1/repair_v2/overlay_merge_diagnostic_20261117T1141Z.json`：生成诊断，记录已完成标签合并时唯一生成题来源冲突及后续核验动作；无发布输出。

- `scripts/annotation/assemble_full_repair.py`：活动合并入口，新增空原题的哈希绑定前序修订来源支持，拒绝无来源/不同题；`tests/test_full_repair_assembly.py`包含对应来源链与原题优先回归检查。

- `artifacts/pipeline_full_v1/repair_v2/overlay_completed_20261117T1144Z/`：生成候选快照，由assemble_full_repair.py合并已完成修订，含输入/监督/工具/审核绑定、342题缺项清单及alignment_audit.json；不代表最终验收，运行中的627项未纳入。

- `artifacts/pipeline_full_v1/repair_v2/overlay_completed_20261117T1545Z/`：生成候选快照；逐项合并全部已完成标签覆盖和888题人物工具覆盖，提供5837库存的去重权威状态（1893历史复用、2889暂定、1055未解决）及800题动态工具缺项；不是最终验收。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/full_unresolved_legacy796_retry_*`：生成冻结队列与计划；输入为最新覆盖层中仍绑定旧base/首轮repair且已有问题的796条未解决记录，排除31张无题图并验证与先前覆盖队列无交集；不含旧答案，供新版像素坐标盲重试。

- `artifacts/runs/20261117T155026Z_pengxingchen-91_full_unresolved_legacy_retry_v5/`：生成运行目录；796条旧未解决标签的第三方API盲重试、冻结源码/配置、原子状态和逐项raw，tmux可恢复；运行中，不代表接收。

- `scripts/annotation/generate_full_coordinate_labels.py`：活动CLI；为没有原题的库存图先盲生成问题，再固定生成问题进行独立像素坐标复核；输入冻结空问题队列/计划，输出独立provisional/unresolved run，不读取旧答案、不训练。

- `artifacts/pipeline_full_v1/repair_v2/assistant_review_v1/full_unresolved_blank31_*`及`artifacts/runs/20261117T155500Z_pengxingchen-91_blank_question_generation_v1/`：生成资产；31张无原题/无既有生成题库存的独立生成计划、冻结队列和prepared run，须在796条任务完成后顺序运行，当前无API结果。

- `artifacts/pipeline_full_v1/repair_v2/missing_tools_20261117T1148Z/`：生成公共工具缺项队列和计划，来自已完成覆盖层的342题，176肢体/166头部；绑定快照及排除队列哈希，不含审核几何，尚未运行。

- `scripts/annotation/prepare_missing_human_tools.py`：活动CLI，--queue-dir/--template/--out，验证并准备仅缺失的公共工具问题，输出兼容历史候选/API入口的独立run，无API/GPU调用。
- `tests/test_missing_human_tools.py`：活动测试，核对缺项集合、输入身份及监督泄漏拒绝。
- `artifacts/runs/20261117T114900Z_pengxingchen-91_full_missing_human_tools_v1/`：生成资产，342题缺项配置/源码及候选后台启动日志，176肢体/166头部；非最终验收。

- `artifacts/runs/20261117T114900Z_pengxingchen-91_full_missing_human_tools_v1/candidate_partial_audit.json`：生成部分核验记录，候选身份、哈希及检测来源检查；不表示运行完成或视觉验收。

- `artifacts/pipeline_full_v1/repair_v2/verification_20261117T1152Z/`：生成验证日志及源码绑定，445项完整unittest通过；不代表最终标注验收。

- `artifacts/runs/20261117T114900Z_pengxingchen-91_full_missing_human_tools_v1/candidate_completion_audit.json`：生成完整候选记录审计，176身份/图像哈希/复用来源/检测来源和API绑定核验；候选图与完整run留NAS，非最终工具验收。

- `artifacts/pipeline_full_v1/repair_v2/review_alignment_20261117T1155Z/`：生成审核来源对齐，绑定完成覆盖层及batch审核哈希，列270变化标签供最终复核；旧审核不能批准变化标签，非最终接受清单。

- `artifacts/pipeline_full_v1/repair_v2/revised_label_review_v1/`：生成修订后实际视觉复核，按batch记录当前标签/原图哈希、真实助手来源及最终候选处置；summary为部分进度，不是全量接收。

- `artifacts/pipeline_full_v1/repair_v2/revised_label_review_v1/assistant_corrected/`：生成助手视觉修订标签，父标签和原图哈希可追溯；不覆盖API原始结果，不代表最终接受。

- `artifacts/pipeline_full_v1/repair_v2/revised_label_review_v1/correction_compilation_audit.json`：生成审计，验证4份助手修订父来源/哈希、标签格式及6题编译，比较公共问题是否变化；含监督答案，仅供验收，禁止作为工具输入。

- `artifacts/pipeline_full_v1/repair_v2/revised_label_review_v1/geometry_resolutions001.jsonl`及`effective_review_summary.json`：生成后续几何纠正与有效处置统计，输入已看原图和绑定标签，保留旧batch未解决记录，3项修订编译6题；非最终接收。
- `artifacts/pipeline_full_v1/repair_v2/revised_label_review_v1/correction_compilation_audit_v2.json`：生成5项修订编译审计，明确闭眼题配对门槛未通过，保留旧4项审计。

- `artifacts/pipeline_full_v1/repair_v2/revised_label_review_v1/correction_compilation_audit_v3.json`：生成当前有效审核审计，按绑定的后续修订覆盖旧处置，验证52个原图/标签身份、10份修订及14题编译；含1项配对不合格，非全量验收。

- `artifacts/pipeline_full_v1/repair_v2/verification_20261117T1215Z/`：生成审核检查点完整测试日志及哈希，445项通过；非最终数据验收。

- `artifacts/pipeline_full_v1/repair_v2/revised_label_review_v1/correction_compilation_audit_v4.json`：生成249图审核身份与修订编译审计，绑定原图/父标签/修订/队列，验证原题不变；不覆盖v3，不代表最终接受。

- `artifacts/pipeline_full_v1/repair_v2/verification_20261117T1302Z/`：生成249图核查检查点完整unittest日志与结果哈希，445项通过；非全量最终验收。

- `artifacts/pipeline_full_v1/repair_v2/tool_visual_review_v1/`：生成实际原图/工具渲染核查记录，绑定公共问题与图像哈希；固定组错误触发扩查队列；fixed_sample_ledger_*覆盖全部198组，保留缺题/缺观察状态；撤回清单供最终发布原图回退，禁止改写旧工具结果。

- `artifacts/pipeline_full_v1/repair_v2/overlay_completed_20261118T0400Z/`：生成候选快照；合并全部终态标签覆盖，提供5837库存的最新去重状态（1893历史复用、3362暂定、582未解决）、8064题及1198题人物工具缺项；不是最终验收。
- `scripts/annotation/adjudicate_full_consensus_geometry.py`：活动CLI；prepare从最新覆盖层选择至少两次独立有效盲审语义一致的未解决项，run在不暴露共识答案的条件下调用第三方API重标像素几何，仅在新答案匹配冻结共识且schema有效时生成版本化暂定覆盖；不训练、不改写历史。
- `artifacts/runs/20261117T200600Z_pengxingchen-91_consensus_geometry_smoke_v1/`：生成真实smoke；4项共识几何重标终态3暂定/1答案冲突未解决，逐项raw和状态留NAS，非最终接收。
- `artifacts/runs/20261117T200100Z_pengxingchen-91_consensus_geometry_v2/`：生成终态运行；377项共识几何第三方API任务、冻结队列/源码/配置、逐项raw、完成审计和恢复脚本，263恢复/114未解决，非人工真值。

- `artifacts/pipeline_full_v1/repair_v2/overlay_completed_20261118T0500Z/`：生成候选快照；有序合并全部终态标签覆盖，最新去重状态为5837库存中1893历史复用、3639机器暂定、305未解决，8397题；alignment_audit验证集合、历史接受来源及输入监督隔离，非最终人工验收。
- `artifacts/runs/20261117T200100Z_pengxingchen-91_consensus_geometry_v2/`及`artifacts/runs/20261117T205200Z_pengxingchen-91_consensus_geometry_retry_v3/`：生成终态运行；前者377项中263恢复/114未解决，后者19项格式/不确定尾部中14恢复/5未解决；completion_audit绑定逐项结果、共识及源码，均非人工真值。
- `scripts/annotation/adjudicate_full_semantic_conflicts.py`：活动CLI；为有冻结问题的未解决库存生成匿名候选机器判断，第三方API裁定读取候选、独立盲复核不读取候选，仅两者有效且语义一致时输出机器暂定标签；保留无题及冲突项，不训练。
- `artifacts/runs/20261117T210000Z_pengxingchen-91_semantic_adjudication_smoke_v1/`及`artifacts/runs/20261117T210500Z_pengxingchen-91_semantic_adjudication_stratified_smoke_v1/`：生成真实smoke；首批4项0恢复，五类分层10项1恢复，证明困难尾部低收益但流程可保守拒绝。
- `artifacts/runs/20261117T211000Z_pengxingchen-91_semantic_adjudication_v1/`：生成运行目录；274项最终机器语义裁定＋候选不可见盲复核的冻结队列、源码、恢复脚本和原子状态，当前tmux运行中；31张无题图不入队，不代表最终接收。

- reports/native_rl_improvement_v1/README.md：当前原题 RL 改进实验报告。specialist/、domain/、orders/ 分别保存六组专用训练、人物动物分流和选项换序的生成记录，输入为冻结验证视图及各模型权重，复算方法和 NAS 位置见报告。
- reports/native_rl_improvement_v1/specialist/check_delivery.py 与 orders/check_delivery.py：独立复算脚本，前者从命令行接收完整 NAS 专用训练目录，后者置于 NAS 换序运行目录后执行；读取训练或换序原始记录，写出 audit.json。

- scripts/native_human_pose_policy.py：活动训练入口，读取冻结人物回答分数、真实工具记录及训练正确动作，输出精确奖励与交叉熵头、验证预测。
- scripts/audit_native_human_pose.py：活动复算入口，重载策略核对来源隔离、人物逐题表现、配对区间及动物组合成绩。
- tests/test_native_human_pose_policy.py：活动单测，验证关节侧别、可见性回退及选项换序。
- reports/native_human_pose_rl_v1/README.md：当前人物姿态策略报告；同目录生成记录包含策略参数、预测、几何与输入绑定、审计统计。完整 NAS 记录位置及命令见报告。

- scripts/native_official_endpoint.py：官方终评入口，冻结发布权重，运行原图、真实工具、各策略与换序，完整提交后读取官方测试答案；运行目录见 progress。
- scripts/audit_official_endpoint.py：完整终评后独立按语义选项复算各分组，检查原始分数、全分母并汇总配对区间与逐题对照。
- tests/test_native_official_endpoint.py：终评回归测试，覆盖工具未请求或失败的原图回退，以及缺预测时评分程序拒绝读取答案。

- reports/native_official_endpoint_v1/README.md：完成的官方原题终评，附冻结协议、两类评分、来源配对区间、逐题压缩记录与 NAS 资源索引，由 audit_official_endpoint.py 生成。

- scripts/native_agent_trajectories.py：从冻结原题及原图 SFT 分数生成缓存缺口、真实 Gemini 示范、学生双路径以及分离的训练输入、示范和难题清单；prepare/smoke/full 使用独立 NAS run。
- scripts/audit_native_agent_trajectories.py：复核训练轨迹、原始调用成本、分类指标与清单，生成紧凑 gzip 记录和审计 JSON。
- scripts/run_native_agent_trajectories.sh：验收小批、顺序执行全量并复算交付，参数为已冻结的运行目录。

- reports/unified_agent_trajectories_v1/：阶段一版本化交付；smoke/ 保存固定小批的输入、监督、难题、逐题状态及成本复算，full/ 在全量核验完成后产生。完整证据与队列保留 NAS。
- tests/test_native_agent_trace_supervision.py：阶段一清单回归，覆盖调用来源误标、遗漏的调用示范及双正确题的动作掩码。

- scripts/unified_native_sft.py：从已绑定示范训练共享语言适配器，保存优化器断点、逐步记录，评估开发集真实自主路由和同权重直答。
- scripts/report_unified_native_sft.py：根据冻结触发条件执行额外强制工具诊断，复核训练动作监督、开发分母和来源配对区间，输出逐题发布文件。
- tests/test_unified_native_sft.py：验证路由使用原图无目标裁剪、共享动作、已发布示范的动作掩码与调用数。

- reports/unified_native_agent_sft_v1/README.md：已完成的统一 SFT 阶段二交付；同目录含训练协议、逐步训练和验证预测、来源配对区间、全工具诊断、核验及 NAS 权重位置。

- [显式几何 Agent 和三种子回答头开发验收](../reports/semantic_gain_v1/README.md)（当前实验交付）。scripts/report_semantic_gain.py 依据开发逐题预测和官方开发标签生成五组分项、配对区间及逐题 TSV。本目录另附运行协议、评分冻结绑定、六个回答头及重放摘要、原始预测压缩文件和可定位 NAS 原始训练轨迹的哈希索引。

## 论文实验 P0

- `scripts/paper_p0_audit.py` 从官方清单、固定运行与下载记录重算划分隔离及 4B、DINO、RTMW 哈希，参数为已有输出目录。
- `reports/paper_p0_readiness/` 为 P0 核验交付，保存 P0_readiness.json、unittest.log、protocol.json、source_freeze.json 与 seal.json。明细来自报告中指定的 NAS 运行目录。

## 论文实验 P1

- `scripts/paper_p1_direct.py` 冻结公开输入，逐排列采集 4B、9B、本计划指定 Gemini 的直接回答与回执。
- `scripts/paper_p1_evidence.py` 逐题绑定旧权重、输入和物理前向，以发布预测核对三个种子的增强 Agent。
- `scripts/paper_p1_crop.py` 从原图取与标记视图相同的裁剪区域，采集三个 SFT 的真实循环排列分数。
- `scripts/paper_p1_ablate.py` 从完整的真实排列分数矩阵逐外层顺序重放七个消融行，封存逐题结果。
- `scripts/paper_p1_local_tools.py` 为开发集构造本地候选选择、标记和足端匹配；写入模型回执与观测耗时。
- `scripts/paper_p1_local_readout.py` 以对应 SFT 重新推理本地标记视图，并用冻结策略作答、封存。
- `scripts/paper_p1_cost.py` 重建开源直答 token 数，对照同题可审计的工具阶段耗时。
- `scripts/paper_p1_metrics.py` 校验封存，输出全分母逐题 TSV、分层准确率及来源配对区间。
- `tests/test_paper_p1.py` 验证循环分数对齐、无效几何回退和来源配对纠错统计。
- `artifacts/runs/p1_direct_20261207T142232Z_pengxingchen-91/` 为 NAS 运行目录，保存冻结输入、独立评分依据与实际模型回执。
- `scripts/paper_p1_report.py` 从封存分数和计时回执生成中文结果、成本资源与报告哈希清单。
- `reports/paper_p1_baselines/` 保存 P1 逐题表、评分与资源报告。`dev_pipeline_latency.json` 包含三种子的开发集逐题配对延迟，`independent_recount.json` 记录独立复算结果，`unittest.log` 保存全测输出，`manifest.json` 列出交付文件哈希。
- `scripts/paper_p1_latency.py` 在同一冻结回答器上逐题计时原图和两种标记前向，再与本地和混合工具阶段耗时汇总。
- `scripts/paper_p1_external.py` 对网关提供的 GPT-4.1 执行两划分真实全循环直答，按题保存用量、后端版本和输出。
- `scripts/paper_p1_recount.py` 独立解析封存输出和金标，逐题核对所有方法、种子及排列，并独立复算转移与 2,000 次来源配对区间。
- `scripts/paper_p1_routes.py` 仅从公开题干、选项与调用前原图 logits 重算六份路由清单，逐题对照冻结策略。
- `scripts/paper_p1_point_format.py` 在同一组盲回执上复算明确标签的 point_2d 足端列表格式，保持冻结裁剪、数值约束和调用策略。
- `scripts/paper_p1_gateway_recovery.py` 对额外闭源模型缺失的真实请求按排列恢复；保存已返回的逐序回执、HTTP 错误和最终封存哈希。
- `scripts/paper_p1_safe_replay.py` 从封存 dev 前向分数复算带一致性门控的本地读出，输出独立的 safe_local_dev.json。
- `scripts/paper_p2_evidence.py` 从冻结训练输入及机器工具回执构造结构化几何、扩框及三种子 Init 基线，输出新运行的公开输入与哈希。
- `scripts/paper_p2_forward.py` 接收 P2 运行目录与种子，批量执行原图及双流循环读出，保存每题物理 logits、token、CUDA 延迟和显存。
- `scripts/paper_p2_gate.py` 在前向封存后读取 train 答案，训练五折来源留出门控，生成逐题、开销、区间和审计表。
- `scripts/paper_p2_recount.py` 从训练集封存 logits 独立重算循环融合、折外系数、错对转换、门禁和配对区间。
- `tests/test_paper_p2.py` 使用合成数据核验本地安全回退、裁剪以及留出标签隔离。
- `reports/paper_p2_dual_stream/` 为生成的训练门禁报告。结构化数值、逐题数据、几何特征和独立复算回执由 P2 脚本生成。
- `scripts/paper_p2_report.py` 读取 P2 结构化结果、逐题成本与独立复核回执，生成中文门禁报告。

### P3a 冻结回答器二动作路由

- `scripts/paper_p3a_policy.py` 使用冻结 train 原图/工具配对收益做五折来源留出选择，输出策略库、OOF 曲线、协议及哈希。
- `scripts/paper_p3a_eval.py` 读取冻结协议与公开原图信息，封存 dev/test 的策略掩码与两种动作的循环答案。
- `scripts/paper_p3a_resources.py` 为评分器拼接 P1 逐题时间和历史 API 回执，用开发集分层均值外推缺失资源。
- `scripts/paper_p3a_score.py` 从盲封存输出逐题评分、配对置信区间、转移计数及两种资源轴的非支配点。
- `scripts/paper_p3a_matches.py` 从冻结评测网格复算精确等预算的阈值混合与重复随机参考、等精度调用率。
- `scripts/paper_p3a_recount.py` 从原图分数、冻结邻域和动作端点独立重算两划分的动作、指标、成本与配对区间。
- `scripts/paper_p3a_report.py` 根据指标及等预算比较生成中文报告和两张 300 dpi PNG 图。
- `tests/test_paper_p3a.py` 用合成输入测试优势、CE、公开选项结构、成本单调性和独立邻域复算。
- `reports/paper_p3a_routing/` 保存生成的协议、压缩策略库、OOF 曲线、逐题记录、指标、图表、单测和独立复算回执。

### P4 Qwen3.5-9B 规模实验

- `scripts/paper_p4_sft.py` 使用冻结 4B 数据和训练目标执行 9B 冒烟、重载与三种子训练，写入独立适配器、逐步日志、显存和耗时。
- `scripts/paper_p4_audit.py` 独立核对 9B 训练顺序、优化步骤和 LoRA 参数，并按冒烟峰值余量及重载结果生成门禁回执。
- `tests/test_paper_p4.py` 用静态边界和模拟设备列表验证显存门禁与 GPU 排除条件。
- `scripts/paper_p4_forward.py` 从 P0 冻结的公开输入和完整 9B 适配器读取原图、标记图与无标记裁剪，逐次运行历史单序前向，封存 logits、CUDA 耗时、视觉 token 与显存。
- `scripts/paper_p4_chain.py` 从封存 9B 前向训练 gain gate 及 P3a，使用历史几何规则生成新门控、4B 门控迁移和所有路由对照的盲预测。
- `scripts/paper_p4_metrics.py` 在封存两划分后评分，生成逐题预测、分支及题型统计、跨规模配对差值、协议和指纹。
- `scripts/paper_p4_recount.py` 独立对齐物理 logits、重放两种门控及路由，复核全分母正确数、调用、转换与来源区间。
- `scripts/paper_p4_report.py` 从封存指标和 4B 历史计时生成中文结果、资源表、跨规模与 Pareto 图。
- `reports/paper_p4_scale_9b/` 为 P4 生成交付目录；全量物理前向与权重保存在 audit.json 指向的版本化 NAS 运行目录。

### P5 新来源采集与盲标

- `scripts/paper_p5_sources.py` 查询 Commons 与 iNaturalist 逐图许可，按拍摄日期和固定检索主题封存原始元数据、来源与候选顺序。
- `scripts/paper_p5_images.py` 校验历史图像指纹，生成无元数据的研究用照片，计算原图及镜像近重复连通分量，输出可用于出题的来源队列。
- `scripts/paper_p5_events.py` 根据公开的拍摄事件分类和动物观察 ID，交叉比对历史与新增图源，为独立来源核验填写线索。
- `scripts/paper_p5_protocol.py` 绑定 4B/9B、几何和 P3a 资产与工作点，用历史 dev 的来源配对误差估计新样本量的精度，生成前瞻协议。
- `scripts/paper_p5_author.py` 将照片送入项目的视觉 API 出题，题目封存后按身体、画面参考系分别请求机器预标注，回执保存在 NAS。
- `scripts/paper_p5_transport.py` 从三份完全相同输入的 HTTP 404 原始回执登记未获响应的采集请求，供固定顺序的出题及预标注恢复使用。
- `scripts/paper_p5_packet.py` 生成含匿名照片的双人离线标注包、署名表、来源核验表和抽检计划，也可比较两份真实人工返回。
- `scripts/paper_p5_review_form.html` 是标注包生成器使用的离线表单，支持逐题作答、本地续填与导出。
- `scripts/paper_p5_release.py` 供独立保管人在收到真实的盲标、裁决、来源核验及抽检记录后生成公开输入和分开的私有金标。
- `scripts/paper_p5_audit.py` 从原始许可、图像、真实 API 回执和分发 ZIP 复算采集统计与隔离检查。汇总进入报告，机器预标注单独导出至 NAS。
- `scripts/paper_p5_final_api.py` 校验独立保管人签发的公开输入指纹、逐图哈希和同目标题对。正式解锁后可按冻结协议运行强 API 直答并封存各排列的回执，`check` 可离线检查。
- `tests/test_paper_p5.py` 使用合成输入验证逐图许可、跨历史近重复、单题请求、匿名盲标及真实人工回执要求。
- [reports/paper_p5_collection/README.md](../reports/paper_p5_collection/README.md) 是本批采集与第三方预标注的中文交接说明。同目录的 `protocol.json`、`metrics.json`、`audit.json`、`independent_recount.json`、`unittest.log` 和 `manifest.json` 记录协议、用量、独立复算与文件指纹。带照片的盲标包、逐图来源和机器回执存于 `artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91/`。

- `scripts/paper_p5_consensus.py` 使用历史参考答案检查两家视觉 API，通过后才生成 P5 机器共识标签与分歧队列。
- `reports/paper_p5_consensus/pilot.json` 保存实际双模型试标的分层成绩、用量、回执指纹和运行位置。

- `scripts/paper_p5_consensus_report.py` 核验双模型回执、图像与选项并生成共识标注、复核队列及审计统计。

- `scripts/paper_p5_consensus.py --gemini` 使用另一批历史题试标并采集 Gemini/Kimi 独立回答。
- `scripts/paper_p5_consensus_report.py` 从原始回执核验两票、封存照片与标签，导出 [Gemini/Kimi 标注及分歧队列](../reports/paper_p5_gemini_consensus/README.md)。

- `scripts/paper_p5_gemini_only.py` 复用 Gemini 冻结回执并补标缺失单题，输出完整题对。
- `scripts/paper_p5_gemini_release.py` 独立核对双参考系、照片、有效回答与分母后导出[单模型数据集](../reports/paper_p5_gemini_only/README.md)。
- `tests/test_paper_p5_gemini_only.py` 覆盖模型来源、缺失与弃答处理。

- `scripts/paper_p5_final_run.py`（在用）以已批准的公开输入指纹、233 个来源组和冻结方法启动 P5 Gemini Direct 及 4B/9B 原图循环前向，入口为 RUN freeze/api/raw。
- `scripts/paper_p5_final_tools.py`（在用）从公开来源生成 P5 工具输入并采集冻结几何流程回执，入口为 RUN prepare/animals/candidates/api。
- `artifacts/runs/p5_final_preflight_*/`、`artifacts/runs/p5_final_20*/`（NAS 生成物）保存公开输入、归组审计、终评协议与盲预测回执。

- `scripts/paper_p5_final_views.py`（在用）RUN prepare/pose/score，以封存工具回执生成公开证据与三种子视图分数。
- `scripts/paper_p5_final_predict.py`（在用）RUN，验证各输入哈希，应用冻结几何与路由并封存盲预测。
- `scripts/paper_p5_final_score.py`（在用）RUN DEST，全分支封存后开封标签，输出逐题记录和配对统计。
- `scripts/paper_p5_final_recount.py`（在用）REPORT，从逐题记录独立计算答对数和转移计数。
- `tests/test_paper_p5_final_score.py`（在用）检查来源聚类和开封先决条件。
- `scripts/paper_p6_protocol.py`（在用）RUN P5_RUN，在开封前固定配对诊断、556 dev 干预和 100 题实测开销的协议与清单。
- `scripts/paper_p6_frames.py`（在用）P6_RUN P5_REPORT，使用独立复算的单题数据生成双规模的同图配对诊断。
- `artifacts/runs/p6_*/`（NAS 生成物）P6 协议、样本指纹与机理/效率原始结果。
- `scripts/paper_p5_final_report.py`（在用）RUN REPORT，从独立复算后的 P5 数字生成中文汇总与身体题图。
- `scripts/paper_p6_intervene.py`（在用）RUN prepare/forward，构造 dev 的可观察干扰目标并运行三种子错框前向。
- `scripts/paper_p6_causal.py`（在用）RUN predict/grade，封存四种条件的 dev 答案后计算全量/受干预计数和置信区间。
- `scripts/paper_p6_live.py`（在用）RUN SEED，逐题逐策略使用全新回执目录测量真实路由、检测、足端定位与回答耗时。
- `scripts/paper_p6_profile_report.py`（在用）RUN，校验三种子无缓存测量记录并统计延迟、token、显存和配对差值。
- `tests/test_paper_p6_interventions.py`（在用）测试四选翻转保持前后轴、框与裁剪边界及真实 API 尝试的计数。
- `scripts/paper_p6_publish.py`（在用）RUN P5_REPORT DEST，导出三项实验逐题结果并独立核算参考系分解、因果转移和实测成本，生成中文论文表。
- `scripts/paper_p6_profile_parity.py`（在用）RUN，以 P3a 开发集盲回执核验预选 100 题 × 三种子的逐题路由；实测脚本不读取核验结果。
- `scripts/paper_p5_usage.py`（在用）RUN，从强直答、候选选择、像素几何、渲染审核与足端观察的原始请求回执复算终评资源，输出 api_resources.json。
- `reports/paper_p5_final/`（已生成）P5 一次性终评中文报告、跨基准表、绝对与配对区间、逐题证据和资源回执；由 paper_p5_final_predict/score/recount/report 与 paper_p5_usage 生成，readme 中给出主指标、限制及原始审计位置。
- `scripts/paper_p6_delivery.py`（在用）RUN P5_REPORT P6_REPORT，在最终全套测试结束后校验已交付 P5 指纹、三项 P6 结果、每个实测记录与导出逐题行，生成交接清单和运行封存摘要。
- `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/card2_live.sh`（NAS）在空闲的 GPU 2 上依次执行三个完整种子并核验、交付 P6c；`live/<seed>/` 分尝试保留实测和原始 API 回执。
- `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/queued_runner/launch.py`（NAS）在 gpuq 分配的本机空闲卡上运行剩余完整种子，按运行写入设备凭证、内存及退出记录。
- `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/last_seed_runner/launch.py`（NAS）绑定前两个已验收种子的封存，在本机 gpuq 的独立作业中从头执行最后一个种子。
- `reports/paper_p6_mechanisms/checkpoint_20261211/` 记录已完成的 P6a/b 指标与独立复算、两份正式 P6c 封存、五次中断的实际额外开销及当前测试结果。

- `reports/paper_p6_mechanisms/rerun_20261211T013058Z-91-6085ae15.json`（已生成）P6c 末种子本次重跑的退出状态、逐请求指纹、实测用量与完整测试凭证，供核对中断开销及正式封存进度。
- `reports/paper_p6_mechanisms/termination_20261211.md`（在用）P6c 末种子 SIGKILL 取证记录。汇集运行回执、队列状态与系统计数，供按时间和容器身份核查终止来源。
- `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/process_logs/20261211T023829Z-91-cbf5e417/`（NAS）本次 P6c 末种子的进程外采样。sample.py 定时读取 GPU 占用、系统内存计数和逐题进度，samples.jsonl 按 UTC 记录运行过程，delivery.log 记录收尾状态。
- `reports/paper_p6_mechanisms/rerun_20261211T023829Z-91-cbf5e417/`（已归档）本次 P6c 重跑的时间线、原始 30 秒采样、HTTP 用量及校验清单。对应 NAS process_logs 目录中的 recap.py 已逐条复核测量与路由动作，并生成 audit.json。

- `scripts/paper_p6_resume.py`（在用）登记 P6c 末种子分段修订，从首个未完成题启动同卡实测，核验配对动作、请求回执和顺序，完成后生成带来源映射的分段封存。
- `scripts/paper_p6_live.py` 的分段入口接受已登记偏移，仍按全局题号轮转策略；各新题三种策略完成后持久化到独立尝试目录。
- `tests/test_paper_p6_resume.py`（在用）覆盖末行截断、整题推进、策略顺序、重复测量与冻结动作校验。
- `reports/paper_p6_mechanisms/protocol_amendment.json` 与 NAS 运行目录 `question_resume_v1/`（登记与生成物）绑定已审计的 78 题、原协议及分段程序，按尝试保存补测和重启记录。
- `scripts/paper_p6_publish.py`（在用）汇总 P6 三项研究，按物理目录追溯分段题级证据，输出逐题记录和扣除正式测量后的额外费用。
- `scripts/paper_p6_delivery.py`（在用）接受指定的完整测试日志，核对两次连续封存和一次分段封存，从全部物理请求独立复算正式和额外用量并生成清单。

- [P6 正式报告](../reports/paper_p6_mechanisms/README.md)汇总参考系题对、工具故障干预和 900 条系统实测。目录中的 `protocol.json`、`audit.json` 和 `manifest.json` 记录协议、来源与交付文件指纹，`metrics.json`、`questions.jsonl.gz`、`independent_recount.json` 和 `unittest.log` 保存统计、逐题记录、独立复算与完整测试日志。
- P6c 末种子的[分段映射](../reports/paper_p6_mechanisms/segments.json)逐条关联物理运行与正式结果。[续跑过程](../reports/paper_p6_mechanisms/resume_execution.json)保存补测分配、退出状态与进程外采样。[请求核算](../reports/paper_p6_mechanisms/systems_cost_recount.json)记录正式请求和历次中断的额外用量。

### SymGuard S1 active

- `src/mirrorframe/spatial_grammar_v3.py` converts the four public question fields into a reference frame, relation and grounding phrases for S1 extraction.
- `scripts/v3_s1_extract_and_baseline.py` freezes the public evaluation population and starts single-GPU extraction with a frozen report directory.
- `scripts/v3_s1_perception.py` consumes the frozen public population, RGB and R2/R5 observations to write per-image metric depth, object uncertainty and keypoints under the NAS run.
- `tests/test_v3_s1_up_sympl.py` exercises the S1 fusion and public geometry pipeline with offline fixtures.
- [S1 使用与评测说明](../reports/v3_s1_up_sympl/README.md) 记录语法、几何假设、盲评分母和运行命令。该报告目录按阶段归档生成的 SHA 绑定清单、复算、盲封存与样张。
- `src/mirrorframe/up_sympl_layout.py` renders hard and uncertainty-aware PNG layouts, symbolic prompts and geometric margins from public metric/posture caches.
- `scripts/v3_s1_baselines.py` consumes the ID and geometry manifests to generate layouts, sample plates and original/symbol-only cyclic VLM records for both frozen models.
- `scripts/v3_s1_supplement.py` grounds compound BLINK entity phrases and printed A/B markers on the frozen depth cache and writes a digest-bound sparse observation overlay.
- `scripts/v3_s1_recount.py` validates both blind model axes before sealing, scores official dev only, and independently counts probabilities, samples, public IDs, and cache checksums.
- [S1 正式样张](../reports/v3_s1_up_sympl/samples/) 共 12 张。输入为冻结公开题、实际源图与已封存三维观测，按 v3_s1_baselines.layouts 生成。逐张图像来源、几何标志与 SHA-256 见 NAS 运行目录的 samples.json。
- [S1 发布回执](../reports/v3_s1_up_sympl/seal.json) 索引独立复算、开发集诊断、原始测试日志、12 张真实样张和 NAS 的逐图／逐题 SHA 清单。实际输入与输出由 S1 提取、渲染及复算命令生成。

### SymGuard S2 active

- `scripts/v3_s2_build_corpus.py` consumes R0 folds, native train labels and S1 public geometry to write the train corpus, fault canvases and blind input manifest under the selected NAS run.
- `scripts/v3_s2_train_and_forward.py` trains and reloads five held-fold adapters and the registered full-data seeds per model. It writes adapter receipts and displayed-order cyclic logits.
- `scripts/v3_s2_recount.py` verifies the adapter memberships, reload fingerprints, blind matrices and decoded-image exclusion before producing a seal and dev-only comparisons.
- `tests/test_v3_s2_oof_dual_stream.py` checks prompt rotation, group isolation, probability alignment, crop bearings and fault applicability with synthetic fixtures.
- [S2 报告](../reports/v3_s2_oof_dual_stream/README.md) describes the public and supervised inputs, derived-label scope, commands, registered protocol and generated audit artifacts.
- [S2 protocol](../reports/v3_s2_oof_dual_stream/protocol.json) freezes the train-label and fold hashes, LoRA and optimization settings, rotation and dev inference protocol.
- `artifacts/runs/v3_s2_*/` contains generated transfer-required NAS inputs, labels, canvases, weights, training logs and predictions. Corpus and blind manifests bind the files used by each completed stage.
