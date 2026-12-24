# 当前进度与续接任务

用途：保存当前阶段、证据位置和可交接的下一步；续接时先读本页。

## SpatialFrame v4 · 单机恢复，原队列只作历史记录

2026-12-24 UTC，分支 `research/spatialframe-v4-secondary-20261224T102252Z`，输入版本 `87cacddc8142b2561d6dbc1a353c0a4c43b1ed5a` 加本轮恢复与路径修改。按用户最新安排，后续研究、开发、调度、封存和评分均以当前接管机为准。不使用 91，不再等待其同步，不推断原队列终态。停止沿用下方双机分工。未重复提交、连接旧机、运行 GPU、训练或评分。

**证据与入口。** [恢复报告和复现命令](../reports/v4_local_restore/README.md) · [文件索引](file_index.md)。本机 `artifacts/runs/20261224T105700Z_*_restore/` 的 README.local.md、local.sh、start.log、regression.log、verified-local.json 保存实际路径、环境、主机、校验摘要和进程记录。本轮私有 verified-local.json 的 SHA-256 为 `51018eba26512dc74061ed2188e841bec00ae2ab2285555dc3c6cd97f4003c55`，记录 22 份清单和 57 份日志摘要。三组续传 PID 3725408、3725409、3725411 已正常退出。首次超时日志、首轮未到齐的原图检查与后续重试都保留在本机。

**已复原。** S0 五个数据快照和三份感知模型回执逐字节匹配，SymPL 的九项来源通过校验。MirrorQA 补齐 48 种图像字节，按官方原切分恢复 2,247/556/1,107 题。已恢复 19,540 题的全部 S3 选题、41,208 条调用计划及专用模型七个视图的处理器报告，三者与历史 SHA-256 完全相同。通过 14,848 份主表图像及 3,155 张归档原图复核，训练重叠按组排除 3DSRBench 20 题、CV-Bench 1 题。四策略回放 915 题、3,660 项决策一致。以上为输入与既有决策复核，不形成新准确率。

**测试。** CPU 回归 `python -B -m unittest discover -s tests -v` 共 838 项，833 项通过，零跳过。v4 178 项全部通过。旧版两个论文测试、训练轴、R4 策略和 v3 预测矩阵共 5 项报错，含子测试共 9 条错误。原始 Fallback 指标、完整 GRPO 观测及策略和矩阵原件不能由摘要重造。日志 SHA-256 为 `0307dd6c2c99ad71e4cc4ca9d08366c21c7922f69f9cb304292248bb78e60834`。

**待办。** 目标数据根缺新建子目录权限。当前数据在同盘私有暂存目录，读取本轮 data-root，不把暂存误作已归位。权限就绪后用本地 publish-data.py 先检查再归位，复核清单。共享模型根已投入使用。Qwen3.5-4B 与 Tiny 检测器已复用。两套 7B 和旧 9B 分词器可用，完整权重仍缺约 52.53 GB。先确认个人存储配额和下载范围，优先 SpatialReasoner 与 Qwen2.5-VL。新实验需满足设备和研究协议条件，保留集关闭，S1 人工验收与 S4 尚未完成。

**Notion 待同步。** 标识 `20261224T105700Z_*_restore`，待同步本节的单机安排、关键摘要、测试边界与报告链接，以及上一轮轴向诊断。两个工作区尚未确认关联项目页，仅定位到提示词页面，未创建新页面，未写入其他项目。

## SpatialFrame v4 · 第二工作树完成 Git 回放和前后分歧诊断

2026-12-24 UTC，分支 `research/spatialframe-v4-secondary-20261224T102252Z`，来源 `26ce8f178a086b2d4010f4882e76bdd32ba81627`。本机运行标识 `20261224T102200Z_*_v4_axis`，主机标签及实际路径见本地 `artifacts/runs/20261224T102200Z_*_v4_axis/HANDOFF.md` 和 inputs.log。无共享 NAS。用户确认仓库维持公开。仅交付白名单代码、文档及聚合产物，未连接 91、未启动 GPU 或等待进程。下方 91 状态为历史记录，四项队列、评分、封存仍归 91 负责，接收新结果前复核来源分支与原端 verified 证据。

**阶段证据。** [诊断及命令](../reports/v4_axis_audit/README.md) · [资源及适配](../reports/v4_axis_audit/resources.md) · [论文判断与验证计划](../reports/v4_axis_audit/research.md)。Git-only 清单 dd6bc588… 核对通过，Python 3.10.22、NumPy 2.2.6 单线程 CPU 重现 S2 四策略 915 题 3,660 个决策。另用合并正反向的公式逐题核对。GitHub 专项 6 项、新增 6 项通过。按来源组重抽 10,000 次，种子 20261224，独立生成的统计与 SVG 均逐字节一致。[统计](../reports/v4_axis_audit/data/stats.json) SHA-256 `1e024c66908e99cc57f3abad89a769224624cb6e46f11a36ac6c4c29ad429253`。

前后同答 252、分歧 84、缺答 4。84 中 52 个前四候选没有相反选项，80 个有 SymPL 解析读出且都与其最终回答一致。排除首对水平位置重合后，靠近与远离边界分别分歧 43/105 和 39/227。跨题型的 S3d 平面替换敏感度差为 +10.46 个百分点 [4.00, 17.06]。历史前后净少 13 题可分为共答 −10 和覆盖 −3，左右净多 17 题。无独立金标或原图，没有逐题致错归因和新增准确率。

**验证边界。** 旧接口的 pidfd 兼容和 v2 路由模块导入已修复，未改旧测试、模型或评分。复用 CPU 测试依赖（Python 3.11.18、Torch 2.5.1+cu121、NumPy 2.2.6，禁用 GPU），补齐已核验的 SymPL 和 PyTorch3D 源码、Open3D CPU 后，`test_v4*.py` 全部 170 项通过，零跳过。全仓 `python -B -m unittest discover -s tests -v` 共 830 项，823 通过，7 个旧测试报错，含子测试共 11 条错误。涉及旧 Fallback 指标、冻结训练轴、R4 策略与 v3 矩阵，以及 Qwen3.5-4B 处理器和 9B 分词器。部分路径指向无法读取的原 NAS。本机完整日志为 v4-final.log 与 suite-final.log，后者 SHA-256 `776e5934dd25566438cee6024ee802820267f4efc33e9cf08cb557d43f8aab3f`。未替代缺失资产、未重训，不称全仓通过。

**下一步。** 优先在独立审核来源固定感知和措辞，用同一题型交叉设置应变与保持，比较单因素的实体替换、朝向极性和位置干预。验收看等预算净纠错、覆盖、双对与双失及来源组区间。S1 人工验收、独立终评与 S4 未完成，不启动重复队列。后续更新只审查原研究分支新增结果，不直接覆盖本工作树。

**待同步。** 本次 Git-only 接管与轴向诊断，目标项目主页未确认。现有检索仅定位到接管提示，未向其写入。待确认关联后只同步本节关键统计、验证边界和报告路径，不上传日志或明细。

## SpatialFrame v4 · 仅 GitHub 接管，91 继续执行 S3g 队列

2026-12-24 17:42 北京时间，pengxingchen-91，工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221，交接来源 7fa36b3e3662948314fc08eed8c8280f3e9e2644。新机按[仅 GitHub 说明](../reports/v4_github/README.md)检查。代码及开发记录可独立使用，实验调度权仍在 91。未连接公司服务器。未更改冻结评分或重启任何实验。

**91 端。** 17:42 调度器运行，独立评分 PID 144106 仍在工作。CV-Bench、MirrorQA、3DSRBench、COMFORT 均 queued，前两项各已让卡一次。作业号、输出位置、验收条件和恢复命令详见紧接下方的 BLINK 交接记录。保留原队列及评分进程，替换服务器时先核实原机状态。只有已完成且 verified.json 和封存相符的结果才可发布。S1 人工验收、COMFORT 扩展、S4 和英文中文终稿仍未完成。

**新机。** 只需克隆本分支，在独立工作分支做离线分析。Git 里包含 [S3g 结果](../reports/v4_s3g_specialist/README.md)、[S3h 匹配](../reports/v4_s3h_spatial/README.md)与[汇报](research_update_20261224.md)。建议先按交接页核对 340 道前后题的 252 道预测相同、84 道分歧和 4 道至少一方未答，检查候选冲突、朝向与距离边界。此处是离线预测对照，无逐题金标或原图。不要把分歧方向当作谁对谁错，不开启保留集。后续通过 Git 接收 91 新的结果提交。

交接清单 reports/v4_github/data/manifest.json 的 SHA-256 为 dd6bc588f0d11be650587ffeee7ede8bfdd307f7938732776dca0b04d08ddd5a。工作目录之外的隔离回放和仓库内 Python -I 回放均重现 915 题的 3,660 个 S2 决策。专项 6 项、全仓 824 项通过，91 本地临时日志 /tmp/sf-git-7fa36b3e/tests.log 摘要 67ffd6fc87be08fd32d74f36457455a97b74cdc3ab0575dbae8bcbc6848e8c01。完整运行、权重和私有输入仍由原机保管，不随本次提交。

## SpatialFrame v4 · BLINK 已评分，余下四项 S3 直答已排队并开启独立评分

2026-12-24 15:10 北京时间，pengxingchen-91，共享 NAS 分支 research/spatialframe-v4-20261221，来源版本 8383e1d6249d4a1d552733daebac99ad14b2cfbf。用户要求空卡时尽量依次执行。保留个人调度器及下述评分会话，**请先查 `gpuq jobs`，不要重复提交**。不改模型、推理参数或既有几何对照。

[BLINK 结果](../reports/v4_s3g_specialist/README.md#blink-复算)来自 93 的 20261223T062318Z-91-c774435d，2026-12-23 16:45 结束，核实无残留会话。400 题 800 次完整回答，封存摘要 9747485058ab6d709ef7743cf016d451bdfbe8cbae10e49a0ba0e611f4431d9f。冻结解析原序 120，补充解析 206，几何 219。双方可答的 320 题中补充解析直答 193、几何 180。不能据总分主张推理领先。

| 提交顺序 | gpuq 任务 | 题数 | 推理次数 |
|---|---|---:|---:|
| CV-Bench | 20261224T070828Z-91-60384c11 | 1,850 | 3,700 |
| MirrorQA | 20261224T070829Z-91-ce238f73 | 1,107 | 2,770 |
| 3DSRBench 真实集 | 20261224T070830Z-91-cdf29afd | 5,157 | 11,686 |
| COMFORT | 20261224T070831Z-91-70ec23fd | 9,360 | 18,720 |

已核验 20 个推理源文件与 BLINK 一致，使用 S3d 固定计划和 SpatialReasoner-7b77d2e6。全队列单卡，最少 23200 MiB 可用显存，单项允许让卡后额外重排 5 次，冷却时可先执行后项。15:10 五节点无空卡，四项都在排队。131 已验收，133 验收另行排队。每项成功后由 91 的独立 CPU 会话 spatialframe-s3-20261224 计分，初始 PID 144106。它只读本地队列，使用本次提交前的固定评分脚本，不占卡，不派发新任务。退出 SSH 可继续，容器重启后需复查。

本批 NAS 目录 `artifacts/runs/20261224T070828Z_pengxingchen-91_v4_s3_queue`。receipts.json 摘要 f45f8ef30779012e3738f6a77060b643d9c7bdf908d3352ba496dde58b1cdc71，含四份任务回执。preflight.log 记录题干、图像顺序和轮换核对，每集合首中末抽验图片，正式推理逐张验摘要。geometry.log 记录几何输入复核。全仓 818 项通过，tests.log 摘要 9c0eade9ac1486c61cc0b95e6fa2120f8c7ae5820686f25533490d7c47c8f7eb。BLINK 离线回放与首次评分逐文件相同。个人控制目录 `/root/.local/state/gpuq/s3-20261224-fHrGhD0U`，评分脚本、启动命令及本批操作记录另存 NAS 运行目录。各次推理原始输出在 `gpuq attempts 任务号 --json` 返回的 run_dir 下的 output/集合名，禁止拼接尝试。

下一步查 batch.json 和各集合 verified.json 指定的 folder。只有成功且校验通过的完整轮换进入汇总。失败查看工作节点 stdout.log，评分异常查看个人控制目录 collector.log 及对应 score.log。所有任务终态处理完后评分会话自行退出。只在确认未运行且需恢复时，从 91 的个人控制目录执行 `bash start_scores.sh`，已验证的结果保留。四集合完成后汇总 S3g 结果并复核覆盖率和共同子集。独立人工验收、未核实的 COMFORT 扩展、S4 多基座三种子和 ACL 双语终稿仍未完成。

## SpatialFrame v4 · BLINK 让卡退出后已新建支持自动重排的作业

2026-12-23 14:24 北京时间，pengxingchen-91，research/spatialframe-v4-20261221，交接前 HEAD 74468cba7ebeeb3bac808df4e294755c4a8e8b5d。旧作业 20261223T020751Z-91-a7d887ca 于 11:23 在 93 节点启动，11:25 检测到同卡多进程，加载权重阶段主动退出，退出码 −15。已确认旧 runner、子进程和会话成员均已退出，日志已同步，仅有 protocol.json，无预测。原记录保留。131 已通过 CUDA 验收，133 的验收作业 20261223T020751Z-91-3c0f2f97 仍在排队。

**请先在 91 查 `gpuq attempts 20261223T062318Z-91-c774435d --json`，不要重复提交。** 个人调度器 gpuq-dispatcher 继续后台运行。新作业正在等待单卡，保留原有 23200 MiB 门槛和 S3f 参数，20 个源文件核验一致。NAS 目录 /root/nas/experiments/gpuq/20261223T062318Z-91-c774435d。submission.json 摘要 90fc27a23c74e15df25d47203f641ad19c1203f8d231d1e642be605508b0a9b8，source.json 摘要 6589ebafa405e1a4109b62feb635bda7540d09dcf68e5226a5e81a5881dff89c。调度器位于 /root/nas/env/gpu_dispatch，见 README.md 和 yield-rollout.json。5 台个人容器已核对版本，40 项测试通过，竞争场景使用模拟 GPU 状态。

仅经核实的让卡允许额外重排 5 次。沿用同一作业 ID，每次使用独立目录从头执行。后续从 `gpuq attempts` 的 run_dir 下取 output/BLINK，仅对 succeeded 且 seal.json 验证通过的结果按 [S3g](../reports/v4_s3g_specialist/README.md) 评分。不得拼接不同尝试的回答。若失败或配额耗尽，先核实终态和原因。CV-Bench、MirrorQA、3DSRBench、COMFORT 未入队，S1 人工验收、S4 与双语终稿仍待完成。

## SpatialFrame v4 · S3 的 BLINK 已在个人队列中，续接先核实任务

2026-12-23 10:08 北京时间，pengxingchen-91，共享 NAS 分支 research/spatialframe-v4-20261221。按用户本次指示开启跨服务器后台自动排队，限全局单卡。控制器 gpuq-dispatcher 正在 91 个人容器运行，三项任务均在排队，未占卡。此轮明确保留后台队列。项目脚本、论文和之前运行均未变动。调度器独立保存在 NAS 的 /root/nas/env/gpu_dispatch，使用说明和部署记录见其中的 README.md 和 shared-rollout.json。29 项调度测试通过，5 台个人容器均通过工作程序摘要和环境导入检查。131 和 133 在首次通过 CUDA 验收之前只接验收任务，编号分别为 20261223T020751Z-91-ab46d399 和 20261223T020751Z-91-3c0f2f97。

**不要重复提交 BLINK。** 在 91 上使用 `gpuq jobs` 和 `gpuq logs 20261223T020751Z-91-a7d887ca` 核实。作业 20261223T020751Z-91-a7d887ca 使用上次 S3h 的 20 个冻结源文件，已逐项对照 3a01b4bfdf377f561e7f21be4c5a5ddf4667ddde，沿用 S3f 单卡参数与 23200 MiB 可用显存要求，自动选择节点。新作业目录 /root/nas/experiments/gpuq/20261223T020751Z-91-a7d887ca，submission.json 摘要 9cc867be3fe5ed86552558ea82c49f6d1a35591eee9fdc588e10a9721da5ed5d，source.json 摘要 fcb9787817a6949e499c94eef38f0c47f1ae8482b4516572da2fad5589a6c035。结果写入该目录下 output/BLINK。

下一步先核实远端状态与输出完整性。作业成功并验证 seal.json 后按 [S3g 评分](../reports/v4_s3g_specialist/README.md)。若运行中因同卡竞争退出，保留现场，核实已结束后用新任务目录按 [S3f](../reports/v4_s3f_sympl/README.md) 重跑，不拼接答案。其余 CV-Bench、MirrorQA、3DSRBench、COMFORT 尚未入队。独立人工验收、S4 和双语终稿仍待完成。

## SpatialFrame v4 · S3i 观察车替换开发实验完成，S3 五集合 GPU 和真实人工回传仍受阻

2026-12-22，pengxingchen-91，共享 NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。源版本 700491663a9f5acf5d47a6327b2155d6531ce80a 加本次脚本，未改动旧代码、数据、前序运行和论文。[报告、复算与审核说明](../reports/v4_s3i_spatial/README.md)、[预先固定的开发口径](../reports/v4_s3i_spatial/protocol.md)、[数据审计](../reports/v4_s3i_spatial/data/audit.json)。

运行 artifacts/runs/20261222T145721Z_pengxingchen-91_v4_s3i_spatial。CPU 85365 及评分、独立校核、页面测试和全仓测试均已退出。measure/seal.json 摘要 cdbea86a8648befb5bcc19def55a64d2472e42ad334ed6cb17d198f0ba31aad0，scored/cohort/manifest.json 摘要 9e704b5823cd97b8e1e97a2d2a98ffc05e806000f701acc9424cfdd9695f2a3e。独立复核初次缺 SciPy，改用四元数乘法，check2.log 记录成功。target2.log 6 项通过。final-tests.log 共 818 项，817 项通过、1 项缺独立 Open3D 跳过，摘要 9dfead0f0b506eb31240a8af423fc733a7567b11d79883c196dadcd6945f8148。首次单测导入路径错误，显式配置后 depth2.log 该项通过，摘要 41c4e502dbbf431c31222f628fc7829afc8518a686645e7fe6d5ca71ccb9323a。

60 张开发图 360 个方向已封存，按预定几何条件计入 282 题。观察者替换 103 对，原几何 98 对双对，重定位观察车 96 对双对。196 个新题干上重定位净少 2 题。不使用保留集。review/dev.html 为新批次 15 题，核实人工来源后以本轮 scored 和报告 data 按时间顺序导入答卷。两轮车辆开发抽检有一题重合。交付区 /mnt/data/SpatialFrame-v4-Review.zip 包含 S1、AV2、S3i 七个盲审页，SHA-256 4f310f9516b88a4f88b751dac572378e22bbd871b9c390b03c57c98cc418b0c9。答卷尚未回传。HTML、私有自动预标、原始模型与完整运行留在 Git 外。

下一步继续[实施计划 S3](implementation_plan.md)。S3g 与 S3h 两次 BLINK 加载遇到同卡竞争，本轮 resources.log 与 handoff-resources.log 记录 91、188、93 三个启用节点 16 张卡均忙或未知。未提交作业，调度器保持停用，未留等待进程。具备稳定空闲单卡时按 S3f/S3h 用新目录跑 BLINK、CV-Bench、MirrorQA、3DSRBench、COMFORT，17,874 题共 37,676 次，完整封存后按 S3g 评分。COMFORT 扩展完整分发未核实。独立人工审核、多基座三种子 S4 与 ACL 双语终稿未完成。

## SpatialFrame v4 · S3h 同题对照与镜像分解完成，S3 的五集合直答仍缺 GPU

2026-12-22，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。源版本 51accc8b7cdf9245f0b2429beacfb6f81cf50b11 加同次离线工具，原论文、旧代码和封存未改。[报告与复现](../reports/v4_s3h_spatial/README.md)、[主表](../reports/v4_s3h_spatial/matched/results.json)、[镜像图](../reports/v4_s3h_spatial/figures/mirror.pdf)。

运行 artifacts/runs/20261222T144427Z_pengxingchen-91_v4_s3h_spatial。91 节点 20261222T144429Z-91-f3d8e07f 加载模型时另一进程占用 18.46 GiB 后失败，BLINK 仅有配置，零预测。after.log 记录复查无空闲候选，调度器已恢复停用，GPU 任务、CPU 审计、本机暂存和测试均已退出。暂存进程 84418 核实 24 个文件与 729 个张量，自动清理，未测 GPU 启动。target.log 7 项通过，final-tests.log 全仓 812 项通过，摘要 538bcfa90f3dbe403edfce21734d894b5c7f4ac98196dde5874be01e1c86235a。

S2 与 SymPL 在 687 道相同真实图题上分别答对 543 和 539，340 对镜像多 20 组双对和 16 组双失。应变和应保持与题型完全重合。HSSD 的 228 题另报，后验 156 对专用模型 169。主审计 ad1bcd5982884e7f747327371f7768322c36c3e7b535799f2f6e2548605783cd，事后分解 21f7b8f0570fcdeac0aa1499ad717d6c7c38e548d0af3bbf879b2ea6b81d016a。均仅用于开发。

下一步继续 [S3](implementation_plan.md)。五集合 17,874 题、37,676 次直答待执行。先 BLINK，后 CV-Bench、MirrorQA、3DSRBench、COMFORT。按 S3f 入口使用全新输出目录，可按 S3h 报告先在同一工作节点暂存权重，单卡资源不足则不留副本或等待器。仅完整封存后按 S3g 计分。COMFORT 扩展完整包待核实。S1 六项审核状态均无真实答卷，S4 多基座三种子及 ACL 英中稿未完成。

## SpatialFrame v4 · S3g 空间模型评分与轮换诊断完成，五集合 GPU 推理待续

2026-12-22，pengxingchen-91，共享 NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。来源 c5248a0c8a5879d763ae77892b92f4177199de47 加同次离线工具。[报告与续跑命令](../reports/v4_s3g_specialist/README.md)、[交互图](../reports/v4_s3g_specialist/HSSD/view.html)、[配对审计](../reports/v4_s3g_specialist/HSSD/audit.json)。原论文、原始数据、S3a 至 S3f 运行未改。

NAS 运行 artifacts/runs/20261222T143116Z_pengxingchen-91_v4_s3g_specialist。BLINK 作业 20261222T143125Z-91-de06a798 在节点 93 加载权重时发生同卡竞争并退出，只有 protocol.json，未生成预测。next.log 三个启用节点无空闲候选，调度器已恢复停用，无本任务运行、排队或等待进程。CPU 复核、浏览器及测试均结束。target3.log 8 项通过，final-tests.log 全仓 805 项通过，摘要 69ae9092bda211e66e367c79cd81061f0944fa83e8a6d72ffed2b24ef419e436。view.log 记录两种宽度和四种交互状态。

复用 S3f 的 HSSD3，确认两版正确数及原序成对差值一致。敏感性解析下原序正确而循环未全对的 76 题中，63 题另有有效错误，13 题只有解析失败。字母位置、未知答案上限为事后诊断。HSSD/bounds.json 摘要 c7738defe02997b675f240f514d6e6e07edb21d1bcbf88afa0a9852b34b8f6bd，view.html 摘要 02a17e08e4fbe3a9e28234600d01424465d390c532a27536f9722b9a75bbf496。

下一步继续 [实施计划 S3](implementation_plan.md)。空闲单卡可用时按 S3f 给出的清单传递命令另建目录从 BLINK 重试，然后 CV-Bench、MirrorQA、3DSRBench、COMFORT。共 17,874 题、37,676 次模型调用待运行，按 S3g 新入口计分。不要重跑已完成的 HSSD。COMFORT 扩展尚无已核实的完整包。S1 六个审核记录均无真实核验回传，S4 多基座三种子与 ACL 双语稿未完成。

## SpatialFrame v4 · S3f 真实图 SymPL、视觉对照和 HSSD 专用模型已交付，S3 仍在进行

2026-12-22，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。来源 ec8e1a54b6d7fe0bd17631e8f5fdf1d320c9ee39 加本次离线诊断，未修改原稿、旧代码及前序运行。[结果、限制及复现命令](../reports/v4_s3f_sympl/README.md)、[运行中固定的口径](../reports/v4_s3f_sympl/protocol.md)、[真实图配对](../reports/v4_s3f_sympl/matched/summary.json)、[HSSD 诊断](../reports/v4_s3f_sympl/hssd/analysis.json)。

运行 artifacts/runs/20261222T091629Z_pengxingchen-91_v4_s3f_gpu。93 节点 20261222T091632Z-91-b625f4a6 和 20261222T112807Z-91-b880d511 成功，SymPL 1,039 题、Qwen 视觉提示 4,040 次。封存 SHA-256 分别为 2d077ff4c343fb80d7c523cfb02c0040a0796f939e73e823446782df73fa2a45、df377e00b081311dea6c87c582a71d59369c92b90dd810a5f097e016a0659fad。HSSD 前两次因清单缺失和运行时同卡竞争退出，未产出答案。91 节点 20261222T115915Z-91-2b0b831f 的 HSSD3 成功，3,532 次调用完整封存 f35a170b874d1afe4cc13c99abea3bffe85318d674acd7006bff58b83b1ab99d。专用模型权重及依赖沿用 S3d，匿名预测已压缩入库。target2.log 8 项通过，final-tests.log 全仓 797 项通过，摘要 4145243237067a27247e4199a5f2706fdc3ed48e0a6bd51957bf195ee02c6f05。

真实图排重三类 1,029 题，SymPL 771、同画布像素规则 765，共同返回的 1,001 题净差零。固定视觉输入共同 991 题，颜色画布 745，几何分区 743，原图 512。HSSD 专用模型按冻结解析原序 900、循环 794，事后完整选项匹配分别 991、915。不得将格式差异解释为几何推理优势。三次完整运行、两次失败尝试及本次测试均已结束。available.log 显示启用节点无空闲卡，调度器恢复原停用状态，未留排队或等待进程。

下一步继续 [S3](implementation_plan.md)。按 S3f 报告从 BLINK 开始逐集合运行 SpatialReasoner，须使用已验证的工作节点清单传递命令。剩余五集合 17,874 题、37,676 次调用。沿用冻结评分，将格式敏感性另列。COMFORT 扩展仍需核实。S1 实际人工核验未回传，S4、多基座三种子和 ACL 双语稿仍未完成。

## SpatialFrame v4 · S3e 最终像素与冻结 CLIP 对照已交付，S3 仍在进行

2026-12-22，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221，来源 91c9452ed956e920583e4339ec4ae87ea411f580 加同次入口，未修改旧论文、原始数据、S3a 至 S3d 的代码或预测。[结果与复现](../reports/v4_s3e_readout/README.md)、[事先固定的开发诊断](../reports/v4_s3e_readout/protocol.md)、[分数](../reports/v4_s3e_readout/results/summary.json)及[事后检查](../reports/v4_s3e_readout/results/balance.json)。

运行 artifacts/runs/20261222T085914Z_pengxingchen-91_v4_s3e_readout。CPU 主进程 47488、评分 47968、事后检查 48130 及测试已结束。复用 S3a、S3d 的封存和 CLIP，依赖与重建命令见报告。main/seal.json SHA-256 d56379d42f65aa6bb1fb8108e1faaa2be4ece3b81704b99d23f39aa270fa069d。已检查 3,376 张画布与 7,013 次 CLIP 匹配，逐题压缩记录入 Git。readout.html SHA-256 82907bf6e00cc238913f8890b694344012d751a4302dffd99e948df7d8416063。初次 Chromium 缺 libatk，使用既有浏览器库后 1280 与 390 宽度实测通过。target2.log 15 项，final-tests.log 789 项通过，后者摘要 0efc15239e5c70b447567eb79c3a9cc65ffa2f19406366baa83cf707d64750c0。

纯像素规则在三套渲染的有效 PNG 上全部还原分区。重投影共同题 991 道，返回原生答案后像素规则 743、CLIP 原图 531、CLIP 画布 435。CLIP 在原画布与交换颜色两次都答对分区的为 0 / 991。更换颜色后每组预处理张量和分差都改变，但首选不变。该结果仅适用于本次模型与提示。单例已验证记录器的图像对齐，尚无正式运行成绩。

下一步继续 [S3](implementation_plan.md)。resources-ready.log 的 3 个启用节点 16 张卡全部 busy/unknown，当前无本任务排队、运行作业或资源等待器。出现空闲单卡后优先用 S3e 的新入口跑完整 SymPL 1,039 题，并核查模型实际接收的最终图。随后按 S3d 跑原定 Qwen 视觉提示 4,040 次和六集合 SpatialReasoner 41,208 次。核验全分母、失败和来源组配对，不能用 CLIP 替代这些结果。未在配置的审核目录及交付区发现新的真实答卷，S1、AV2 人工状态不变。S4 及 ACL 英中终稿未完成。

## SpatialFrame v4 · S3d 全量几何与画布对照，S3 尚未完成

2026-12-22，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221，源提交 55f2fea8cb1482f2d403fe780b1e15da4931f228 加本次脚本。原论文和前序运行只读。阅读[开发报告与复现命令](../reports/v4_s3d_fullscope/README.md)、[场景审计](../reports/v4_s3d_fullscope/scene/audit.json)、[渲染复算](../reports/v4_s3d_fullscope/scene/canvas.json)及[身体读出](../reports/v4_s3d_fullscope/body/audit.json)。

运行 artifacts/runs/20261222T072837Z_pengxingchen-91_v4_s3d_fullscope。按 S3a 冻结范围完成 3DSRBench 3,267/5,157、HSSD 1,010/1,666 和 MirrorQA 779/1,107 的开发几何对照。1,394 个有效场景的完整解析和画布颜色读出逐题一致。联合选框的净增需拆开共同可答时的纠错与覆盖变化。局部图像在 MirrorQA 原图净增 28 题，镜像成对仅净增 1 题。未打开独立终评，未新增人审证据。

检测 PID 39053、朝向 PID 40248、姿态、局部视觉、深度、重放、轮换及评分已正常完成。全量检测、深度、朝向、重放及画布摘要见运行目录各 seal.json，scene/audit.json 的 SHA-256 为 4ebb71a1aed4abbfea43f03259d496386a000f06aa314c9002480130aa5f17ee，body/audit.json 为 e1cafaa088d1ce30922b7ba27822605f7698b7a9d515e5b3ad8e2b52f4080b84。事后反向读出首轮遗漏批次文件、深度回退首轮容器类型不一致，在核验阶段中止，修正后全量复核通过。targeted5.log 35 项、tests2.log 774 项通过，tests2.log SHA-256 1d4cd191c5466e244a432911b1312e96c3b21f5748db8408e5748b76194b553b。portable-verify.log 记录重新解包后全量离线评分一致。

NAS 留存 /root/nas/model/SpatialReasoner-7b77d2e6、/root/nas/model/depth-anything-v2-small-5426e4f0、/root/nas/model/clip-vit-b-32-laion2b-1a25a446 及原 S3b 权重。下载 PID 40977 已正常退出，24 个文件和 729 个张量通过核验，摘要及处理器版本见 sr-demo/protocol.json。使用报告中 overlay-direct.tar 和源码归档，临时目录可重建。GPU 单卡两次启动均在生成前失败，见报告中的作业编号和 NAS 日志。最终资源快照 resources-final.log，未运行 GPU 等待器。原版和直答均不能以部分输出计分。

空间专用模型首个 CPU 示例在 128 个 token 被截断，保留当时代码于 sr-demo。完整示例 PID 46473 正常退出，使用 512 个 token 上限，189 个 token 后返回可解析标签。sr-demo-full/seal.json 摘要 276c0e6c8052892fa1779cc6e75b1ab4ce09c466cbabf8a94db4d0090db52362。单例无金标。两次 GPU 尝试均已退出，调度器恢复原停用状态，未留运行或等待任务。

下一步继续[实施计划 S3](implementation_plan.md)，按[报告](../reports/v4_s3d_fullscope/README.md)在一张空闲 GPU 上先完成 SymPL 1,039 题，再执行视觉提示 4,040 次和六集合直答控制。三个启用节点共 16 卡本次结束时均忙或状态未知。直答计划 19,540 题、含轮换 41,208 次调用，SHA-256 b36ac00beda08a6b5705ae58372e3b8aed9aa3dd022bcc4fdd9f806aea62ef72，尚无基准答案。COMFORT 扩展完整数据未核实。S1 独立人工核验尚未回传，S4、多基座三种子及 ACL 英中终稿仍未完成。

## SpatialFrame v4 · S3c 三组几何对照已交付，S3 仍在进行

2026-12-22，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。源版本 62172929fda6c35c0caafea122b116b9b5de8567 加同次新增的推理入口和工具，具体代码摘要见[主审计](../reports/v4_s3c_geometry/audit.json)与[追加诊断](../reports/v4_s3c_geometry/parallax.json)。原论文与前序运行只读。[结果、限制与复现命令](../reports/v4_s3c_geometry/README.md)。

NAS 运行 artifacts/runs/20261222T070940Z_pengxingchen-91_v4_s3c_comfort。S3a 范围不变，复用 S3b 的 Orient Anything 和 v3 感知缓存，详见报告。CPU 的 main（PID 36975）、natural、parallax 运行、评分与测试均已正常退出，未留等待进程。主审计 SHA-256 3286c4c897522536be2b458f545b11891a7a9606a9d0e89cf821c3743f6ed82f，追加汇总 7d82569f746ad688bf46b7a3d07ac8a5e87c63c16687707ce7469a2b43b72f39。targeted2.log 16 项、tests2.log 739 项全部通过，主运行及追加运行的封存值保存在两份审计中。

按题切换视角使 COMFORT 的同图三题全对达到 2,469/2,880，但固定图心可达 2,590/2,880。自行车、笔记本电脑占物体视角错误的 250/315。CV-Bench 三项 1,682/1,850，BLINK 三项 219/400。已保留多视角 33/133 及后续诊断。沿用已接触数据，仅供开发。未据此调整正式协议。

下一步继续 [S3](implementation_plan.md)。resources.log 记录三个启用节点共 16 卡均 busy/unknown。具备资源时按 S3b、S3a 既定入口完成 1,039 道原版 SymPL 和 4,040 次视觉对照，核查覆盖与失败，区分完整和排重结果。可独立推进空间专用模型适配、3DSRBench 全量与 HSSD 及 MirrorQA 的几何对照、COMFORT 扩展可得性核查。新来源应加入偏心、多实例和非侧向反事实，单列自行车与笔记本电脑朝向错误的裁剪核验。S1 实际人工核验未回传，S4 及双语稿仍待完成。

## SpatialFrame v4 · S3b 原版流程单例跑通，S3 全量评测未完成

2026-12-22，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。来源 422fdc3f2bd27a99744eeb581ecea1caea641f8e 加本次新增脚本，单例封存记录了运行入口及适配代码摘要。未改原论文和前序运行。见[报告、环境与命令](../reports/v4_s3b_runtime/README.md)、[六次调用](../reports/v4_s3b_runtime/demo.json)、[输入核验](../reports/v4_s3b_runtime/inputs.json)。

运行 artifacts/runs/20261222T065328Z_pengxingchen-91_v4_s3b_sympl。复用 /root/nas/model/sympl_v1，新增经核验的本地 BERT 词表及配置。独立依赖见报告。本轮先发现上游检测模块第 367 行未配对引号，check1.log 记录失败，内存修复后 check2.log 记录三份感知权重实测。Qwen2.5-VL-7B、DINOv2 与固定上游文件通过校验。CPU 只运行作者示例一题，控制器解析、定位、精修、投影和读图均完成。Left 与解析结果一致，不计为准确率。demo1/seal.json SHA-256 d3752c0c080e964552420f590cf0b7f1635a19d71d652cc0be4e28cee244e410，demo.json 767cc79eda7bb8370ff92b0907778ac27b329283fa5233afe55fc45c09d1bb4c。外层 zsh 在推理和首次全仓测试完毕后写入只读 status 变量失败，已独立复核示例封存、调用与最终像素，未重复跑模型。专项 11 项通过，重新执行全仓 723 项，29.983 秒，退出 0，unittest-confirmed.log SHA-256 b9d108c85106b3b77b04a5623455200e751abc05ccad292adffc82efe6cdab0b。下载、测试与 CPU 作业已结束，没有 GPU 等待器。

下一步继续 [S3](implementation_plan.md)。已逐一核验 1,039 题的 937 张不同图像及提示。gpuq 的 resources.log 显示可调度节点无空闲卡，未生成正式模型预测。单卡可用时按报告使用 S3a 的冻结 RUN，先验证真实 GPU 兼容性与显存，再完成 S3b 1,039 题和排重 1,029 题计分，另在原环境跑 S3a 四条件 4,040 次推理。保留原始模型失败，不因解析或漏答缩小分母。还需空间专用模型、独立几何 Agent、全范围评测和可得扩展核验；无卡可继续完成这些对照的独立实现。S1 两套真实人工审阅结果仍未回传，S4 正式评测和双语论文未完成。

## SpatialFrame v4 · S3a 固定感知对照已完成，S3 继续

2026-12-22，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。基于 bfdfc3f178435fcc6610b75f079915427608cdc4 加本次新增脚本，旧 v3 和原论文只读。[报告与命令](../reports/v4_s3_sympl/README.md) · [主表](../reports/v4_s3_sympl/audit.json) · [配对分解](../reports/v4_s3_sympl/binding.json) · [视觉输入](../reports/v4_s3_sympl/visual_seal.json)。

运行 artifacts/runs/20261221T163303Z_pengxingchen-91_v4_s3_sympl，评测清单 SHA-256 9842cc92ed30500345ef7c3279a55b93b6cc82e0ee147cc51f9ea226ae9073c6，主表 2fe9bf2b901c9b891ebf512bd74398757b2b7ab039874900905d0c7591e05aa9，配对分解 973b5c47518a78f068fe96a0cf8c9e5fb1a87c539a707d00defbf5daec04e80e。旧观测几何在 1,029 题中画布 754、连续 738，966 题均可判时分别 737 和 738。按作者取点得到全分母 743 和 734，共同可判 735 和 734。画布主要多答了退化题。尚无证据支持画布独立提升，也不支持宣称等效或 SOTA。

/root/nas/model/sympl_v1 留存三份权重、六份源码归档，[资产清单](../reports/v4_s3_sympl/assets.json) SHA-256 6019fc86c129a8e5080d3978fc19678e9f0fa00fbe7f1483f574120670fd460d。网络中断后只续传权重分片，最终全部校验通过。Open3D 0.19.0 CPU 与 libGL 使用本机 /tmp/sf4s3 隔离目录，未改全局环境。首次视觉包出现编号遮挡，保留 visual 作废，切换 visual_v2，seal SHA-256 90594ca7a0ad84e76452ccfb7686e27eaac64deba288dad2690c24045a891d6e。4,040 份输入逐一解码，四种提示各一例处理器通过，见 check_v2.log。早期全仓测试在 Open3D 用例处退出 143，修订版重新完整跑通专项 13 项及全仓 712 项，49.314 秒，unittest-v2.log SHA-256 c94a9cc4d5bc082741fb59adbc55bf03834ea7f34fad7030544818d5b17985d3。所有本次下载、核验和 CPU 任务已退出，未运行 GPU 推理，无等待任务。

续接 S3 时先按[实施计划](implementation_plan.md)和报告检查实际资源。gpuq 记录 resources-v2.log 显示 91、188、93 共 16 张卡均 busy/unknown。可用卡上用上述 RUN 和新输出目录跑四条件 7B，核实 4,040 份原始回答及缺失分母。另需完成原 SymPL 的真实 Qwen 解析、候选精修、原权重感知及读图，另列可比性与失败，确认 COMFORT# 等扩展可得性。还需补空间专用模型和几何 Agent，对完整 19,540 题及排重范围按适用协议实测。未完成 S3 或 S4。S1 两套盲审包仍待实际人工回传，保留集不得用于调参。

## SpatialFrame v4 · S2 视觉验证开发实验已完成

2026-12-21 UTC，北京时间 12 月 22 日，pengxingchen-91，NAS 工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。基于 2982bc26c20658cfcba915d50d08b44a3f939d6a 和本次新增脚本。未修改原始论文与 v3 工作区。只读 v3 固定几何、S0 范围与冻结预测、上一阶段 AV2 开发集，沿用 Grounding DINO tiny a2bb814d 和 Orient Anything ecfa0898。GPU 查询无空闲，CPU 完成实测，3DSR 四个工作进程、AV2 单独进程均已退出，无等待程序。首次准备 3DSR 输入时旧工作树模块路径冲突，修正校验依赖后从头提取成功。未混用中断预测。

[结果、命令及决策](../reports/v4_s2_verification/README.md) · [主审计](../reports/v4_s2_verification/audit.json) · [事后上界](../reports/v4_s2_verification/ceiling.json)。运行 artifacts/runs/20261221T161542Z_pengxingchen-91_v4_s2，审计 SHA-256 10109c406a58dde1d43444b13a30dd79e8c91ca36ce7185234239daad8949477，上界摘要 cfd7d9ef7c6c9051c52486d5dfbd2e230b4367f1cbc642a23e0f091042ecb91e。专项 11 项及全仓 unittest 699 项通过，29.924 秒，run 内 unittest-final.log SHA-256 0b338cc0720cee8fa66313df0c4e0f2a90f187bfc79c5315847320078c33c60b。摘要、脚本随 Git，逐题观测、动作和结果留 NAS。

915 题上多假设解析几何 699 正确，首选 692。相同 180 次联合重检、180 次镜像核验下，信息增益 685、边际优先 693。可事后择优的单次和双次上界均为 713，双次独有纠错 0。AV2 开发集每类检查 24 次，按信息量 229/240、边际 232/240，原方案 230/240。S2 不支持启动序列 RL。多假设相对首选的改善区间跨零，旧 Probe-Allo 仅为历史回放。

下一步按[计划](implementation_plan.md)推进 S3。先核对原 SymPL 代码和协议及完整可得数据集，实施同协议对照、视觉提示、空间专用模型及几何 Agent 基线，实际复现和外部引文分列。保留无画布解析、未置零边际和简单回退的强对照。不宣称 SOTA。S1 两套盲审包仍待实际回传，未用保留集调参，正式终评继续要求来源与人工验收及样本量复核。收到答卷可按下方两轮记录独立处理。

## SpatialFrame v4 · S1 三车视角开发试验已交付，人工与独立终评仍待完成

2026-12-21 UTC 至北京时间 12 月 22 日，pengxingchen-91，NAS /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。运行基于 fa934bffeaa3a8e6530a60fb51858ef53c89473b 加本次新增脚本，推理源码与逐题预测摘要在 [predictions.json](../reports/v4_av2_pilot/predictions.json)。沿用 v3 Grounding DINO tiny 和 Orient Anything 快照。CPU 推理、来源审核、离线页面测试全部结束。GPU 查询无空闲设备，未启动 GPU 任务或等待进程。无训练、终评、论文改动或待恢复计算。

[中文结果和复现命令](../reports/v4_av2_pilot/README.md) · [审计和版本](../reports/v4_av2_pilot/audit.json)。run 为 artifacts/runs/20261221T155622Z_pengxingchen-91_v4_s1_av2，依赖上次 COCO 运行历史索引和 /root/nas/datasets/spatialframe_v4/av2_sensor_v1。审计 SHA-256 15259e1dd0408230b9b5319e00a5d7fa1565d83cbcf917411ff339628984d8e8。专项 12 项、完整 unittest 688 项通过，38.840 秒，run 内 unittest.log SHA-256 1d3127a5f11c9a548cbd4d26c2069ea29bb578a598e9fba05086ecfdce7ca4b7。Git 收录代码和紧凑记录，输入图、逐题预测、轨迹和抽检页保留 NAS，sites.json 为初查，最终分组取 site_clusters.json。许可 CC BY-NC-SA 4.0。

三车开发 60 张图 240 题，近似几何总分 230/240，车内 102/112。相对简单朝向配对净增 2/60，区间跨零。10 道车内错题中有 7 道未通过车辆框匹配代理检查。跨城候选保留 300 张 1200 题未开封，保守时空聚类 182 组。冻结前根据可用规模改用 WDC 和 PAO 开发，按 cohort/manifest.json 及其成员表取数据。AV2 已提供开发 12 题、保留 60 题盲审包，COCO 另有 75 题，均未收到真实审核结果。保持 evidence_verified=false。回传后分别按来源和轮次导入，分歧或不确定整组扩审。

下一步按[实施计划](implementation_plan.md)推进不依赖人工回传的 S2 开发。在 v3 已暴露的真实多实例题和新开发图上做候选实体与朝向、重定位、简单回退和原始边际、等成本查询验证的对照，明确重算受影响的视觉输入与输出。S1 现有两套候选只能做受控验证，正式终评仍需真实强对照的分歧率、来源及人工验收和足量独立组。不得据此宣布方法创新、SOTA 或终评完成。

## SpatialFrame v4 · S1 受控语言试验已交付，独立终评来源与人工审核待完成

2026-12-21 UTC，pengxingchen-91，NAS /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221。基于 e10fc6c43ddad8514c0bee2b45739499e3a3aabb 和本次新增脚本运行，推理时的 dev 与预测接口摘要见 [audit.json](../reports/v4_s1_pilot/audit.json)。交付前增强了审核导入约束、关闭清单读取句柄，补做来源隔离、候补和补抽。原始历史索引首次遇到非 COCO 的 HSSD 档案，已改为仅从 COCO 包补原图，公开输入仍全量索引。最终筛查、预标、CPU RTMW 开发推理、审计和离线页面冒烟已结束，无训练、GPU 占用或等待进程。未改 v3 和原始论文。

[中文报告、命令、样本量与下一步](../reports/v4_s1_pilot/README.md)。运行 artifacts/runs/20261221T153743Z_pengxingchen-91_v4_s1。数据 /root/nas/datasets/spatialframe_v4/coco2017_v1，模型 /root/nas/model/rtmw_pose，压缩包、RTMW 和逐题摘要见报告。audit.json SHA-256 abece71ee6e980b7a9a4e8443cf35526684af9e445a34b6cfcc6caef9f8c25ea。专项 11 项通过，完整 unittest 676 项通过，30.200 秒，run 内 unittest-final.log SHA-256 a2177465b32a1e5ace73a06a81fbc22181029a36fcb72393780dd0f4c6be9365。Git 仅收录代码、报告和清单，逐题文件、原图、答卷与日志留在 NAS。原始页摘要见 audit，补充和补抽页分别为 276065d45b531e02ddf1160e128c8fcb7743aeec7879de611899b98a59e451bb、262440f22d962335ccbf9961c7a6462d43516c842417734572792195d4e1d29a。

开发 60 图 240 题，自动预标下规则与姿态模型 234 题正确。候选保留 300 图 1200 题未推理，必须按 supplement/cohort/strict_ids.json 取原批次剔除 9 张和有序候补 9 张的并集。原保留第 9 组需计入 redraw 的重新抽检。四个批次首轮共 75 题，已提供离线盲审页，实际人工审核 0，evidence_verified=false。收到真实答卷后按批次和轮次导入，有错或不确定整组扩审，逐项处理争议。仅凭 COCO 来源无法断言事件或模型训练独立性。

下一步继续 S1 的多实体、观察者和 3D 开发设计，寻找有事件溯源的不同数据源，使用真实竞争方法的开发分歧率重估规模；独立推进不依赖人工回传的几何候选与强基线准备。受控题只用于基础能力检查。独立性与人工验收通过前不得开封终评，不据此宣称 SOTA。后续顺序见[计划](implementation_plan.md)。

## SpatialFrame v4 · S0 八组 CPU 诊断完成

2026-12-21 UTC，pengxingchen-91，NAS 独立工作树 /root/nas/spatialframe_tasks/spatialframe-v4，分支 research/spatialframe-v4-20261221，基于已交接的 v3 bf4433d300b29e61be598ff97e6e9c6b637fcd2f。沿用 v3 S0–S4 资产、Qwen2.5-VL-7B-Instruct 和 Qwen3.5-4B 预测与路由头。本次只有 CPU 复算和小路由器训练，进程已退出，无 GPU 推理或等待。原工作区和论文未改。

[诊断报告和复现命令](../reports/v4_s0_diagnostics/README.md) · [逐题证据位置、代码和输入摘要](../reports/v4_s0_diagnostics/audit.json)。run 为 artifacts/runs/20261221T153026Z_pengxingchen-91_v4_s0，含从本机临时空间汇入的几何结果。审计 JSON SHA-256 bd7f0eaac6602de48e0ccf2b3c3f4d38f39f8bcd887b455e3ce5b076b3877259。复核 306 个单元。全仓 unittest 665 项通过，45.878 秒，run 内 unittest.log SHA-256 3276c9b89d6538a2446229de8b81db572f42c0e9983be6e02d375690784e84c4。逐题数组、日志与历史大资产留 NAS，代码、汇总和审计摘要随 Git。

S0 结论为仅多实例解锁在 3DSRBench 和 CV-Bench 上方向相反。候选支持度的 AUROC 低于未置零边际。Probe-Allo 在已知结果后追加，E07 只改解析器及决策特征，仍使用旧视觉证据。v3 标签已暴露，P5 保持 evidence_verified=false。下一步按[阶段计划](implementation_plan.md)启动 v4 S1 独立来源和语言对照，不把旧样本或合成故障重新标作盲测。

## SymGuard S6a/S6b · 已定稿交付

2026-12-17 UTC，主控 pengxingchen-91，共享 NAS，分支 `research/symguard-v3-20261216`。S6b 接续 S6a 提交 `bc6b4d975538fe9e3813cb4753b5de53e51258b8`；冻结证据仍取自 S5 交接 `13b7a3058e9db85fe3ab9307a1b17cd54bcd65d4`。本阶段仅用 CPU，构建、渲染与测试均已退出。

[定稿 PDF](../paper/acl_symguard_v3/main.pdf) 共 11 页，SHA-256 `f5d0567776f902d73dabc552572f52eb6dcde504cc956514dc498f0e699270ba`。[审计与签核](../paper/acl_symguard_v3/paper_audit.json)记录主控对 11 页、4 张图、6 张主表、4 张附表的视觉审阅。第 6 页 Figure 3 已改为 “and early-exit flag”，与[中文稿](../paper/acl_symguard_v3/manuscript_zh.md)“是否早退”一致。交付助手复核最终页图，新旧 150 DPI 页图仅该题注一行有像素变化，待审项为空。主控可直接复看 `/tmp/acl_symguard_v3_preview/page-06.png`。

按[构建说明](../paper/acl_symguard_v3/README.md)核验 S0–S5 封存，隔离重建图表、中文稿与数字宏，逐文件比对通过。独立复算 328 个准确率单元，核对 36 项文献。四步编译后加跑一次 pdfLaTeX，行号稳定；Conclusion 在第 8 页结束（页高 68.26%），Limitations 从第 9 页开始。Overfull 盒、未定义引用、未定义交叉引用均为 0。

论文主结果沿用冻结口径：9,349 道代表题，7B / 4B Balanced 相对 Direct 分别提高 8.54 / 6.49 pp。4B 单卡分阶段实测中，Balanced 与关闭早退在 120/120 题预测一致，相对加速 1.094（95% CI 1.069–1.123），相对 Always-On SymPL-Det 为 0.954（0.928–0.983）。

全仓 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 660 项，耗时 30.126 秒。[完整日志](../paper/acl_symguard_v3/unittest.log) SHA-256 `0933556f6b778c1be5c64bd936e42e9d7ac67d586dc20705a6ba2eb33c4da611`。主仓归档目录为 `/root/nas/spatialframe/docs/paper_acl_symguard_v3/`，同一交付包包含可编辑源、重建脚本、PDF、签核与测试日志。完整重建依赖前述 NAS 冻结运行。此阶段以归档逐文件 SHA-256 相同、任务分支远端 SHA 等于本地交付提交为验收条件。

## SymGuard S6a · 论文已编译，待 S6b 主控逐页终审

2026-12-17 UTC，主控 pengxingchen-91，共享 CIFS 工作树，分支 `research/symguard-v3-20261216`。论文构建输入快照为 S5 交接提交 `13b7a3058e9db85fe3ab9307a1b17cd54bcd65d4`；S1–S5 的推理源、run ID、配置及模型身份见下方原交接和各自 seal。S6a 全程 CPU，仅重放冻结的小型预调用路由头，无新模型训练、推理作业或 GPU 等待。TeX、核验、图像导出和测试进程均已结束。

[英文匿名 PDF](../paper/acl_symguard_v3/main.pdf) · [中文对照稿](../paper/acl_symguard_v3/manuscript_zh.md) · [构建命令](../paper/acl_symguard_v3/README.md) · [核验回执](../paper/acl_symguard_v3/paper_audit.json)。PDF 共 11 页；Conclusion 末行位于第 8 页高度 68.26%，Limitations 起于第 9 页。PDF SHA-256 `f2610e1abbdb1c277bd57e48962aea7f909da1f089b71482c90a800ca355cbf6`。四份矢量图/300 DPI PNG、六张主表、附表、数字宏与双语稿已保存。临时目录重建一致；校验 S0–S5 回执及输入、328 个独立准确率单元、36 项文献元数据、ACL 匿名样式、实际 PDF 边界及稳定行号。0 个越界排版盒、未定义引用或重复标签。参考文献续于第 10 页，附录第 11 页。

实际错误路径与书写口径：反转后的 7B / 4B 错误中，244/636、260/632 属于共识早退，387、372 次错误已调用双流；不能将多数失败归因于短路。实体桶和 CV 全集/多实例切片采用各自的分母。7B COMFORT 有 CE 策略略高于 Balanced。S5 权重下限由 27,299.82 MiB 换算为 26.66 GiB；部署种子相对 Det 的精度差用未舍入值为 +15.17 pp。

已执行 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v`，660 项通过，30.218 秒。[全量日志](../paper/acl_symguard_v3/unittest.log) SHA-256 `a73f4cb961a2edd04134b969d475b3fba4da15e550681efb7d27523fe82c305b`。论文源、工件和回执归 Git；完整重建还需各阶段留存的 NAS 归档。主控当前机器上的 11 张 150 DPI 页图位于 `/tmp/acl_symguard_v3_preview/page-01.png` 至 `page-11.png`，已检查全页尺寸、图表及非空页面，可由 PDF 再生成。下一步 S6b 由主控逐页确认匿名版的图表细节、字号、可读性与双语表述，记录真实终审意见。

## SymGuard S5 · 单卡分阶段实测与复算已完成

主控 pengxingchen-91，共享 NAS 分支 research/symguard-v3-20261216，推理源为 c003f44c6d99283b0c602f66438e33afaf1f3ec4 加 gpuq 源码快照。运行 `artifacts/runs/v3_s5_20261217T095446Z_pengxingchen-91`，作业 `20261217T095446Z-91-6a6ebe28` 在节点 93 / efc06db748fc / RTX 4090（GPU-6f7e4165-29ee-384a-3134-27ff388f0a97）退出码 0。拥有节点已确认 runner 2458485、child 2458487 与显存监控退出。旧同驻预检保留。冻结样本、权重校验、部署种子、快照摘要、复现命令见[实测报告](../reports/v3_s5_latency/README.md)。

staged_resident_24gib 协议覆盖五臂各 120 题，保留原始 4B、9B、深度、朝向和姿态模型。正式采集前完成三题多分支及追加 F_CAM 冒烟。设备物理采样峰值 20,393 / 24,564 MiB。600 条总时钟与分项和最大差 0 ms。Balanced 与 NoEarlyExit 在同一批现场题上 120/120 同预测；相对后者物理加速比 1.094（95% CI 1.069–1.123），相对 Always-On SymPL-Det 为 0.954（0.928–0.983）。五臂动作与 S3 均完全一致，四个非 Direct 臂各有一题预测偏差。Table 6 的总耗时仅含常驻阶段的同步墙钟，排除阶段间权重加载。

[盲封存](../reports/v3_s5_latency/seal.json) SHA-256 为 `c44915597909003164743cf02290ab59147095bd9faf74e68e0cd03c58bcf395`；[独立复算](../reports/v3_s5_latency/independent_recount.json)记录各系分项、区间及对账；[指标与 Pareto](../reports/v3_s5_latency/latency_metrics.json)供 Figure 4c 调用。全套 655 项测试通过，29.940 秒，[日志](../reports/v3_s5_latency/unittest.log) SHA-256 为 `4d951f797406b6c7057cb1ba1e2cf1f6c03ec3b74872423e6b6b8e4d6041d4fc`。Git 保存源代码、轨迹和紧凑证据；运行目录保留显存原始采样，跨 NAS 做逐阶段独立核验时需转移。无中断或待续 GPU 任务。下一阶段 S6 按[研究路线图](plan/symguard_unified_perspective_reasoning_v3.md)接入封存的 S4/S5 结果，Figure 4c 使用实测均值和对应准确率，并标示分阶段计时边界。

## SymGuard S5 · 单卡容量预检已执行，实测阻塞

主控 pengxingchen-91，分支 research/symguard-v3-20261216，源码基线 02083b1fad08d0ccc0b2740e2e57339e58d6e792。运行 `artifacts/runs/v3_s5_20261217T094151Z_pengxingchen-91`。CPU 从 S1 正式 9,905 题抽出 120 题，四系各 30 题、118 个来源组。顺序及公开输入摘要 `2b4f20746574272444bd25c9e4e87113e1164707d0d556898a4dc6d8b7f24343`。未开启金标。[预检报告与复现](../reports/v3_s5_latency/README.md) · [抽样](../reports/v3_s5_latency/sample.json) · [容量与权重校验](../reports/v3_s5_latency/capacity.json)。

单卡 gpuq 作业 20261217T094242Z-91-d7d49596，节点 93 / efc06db748fc，RTX 4090，GPU-6f7e4165-29ee-384a-3134-27ff388f0a97。节点实测总容量 24,564 MiB，4B 基座与冻结 9B 局部选择器仅 bf16 权重已需至少 27,299.82 MiB。S2 部署种子 20261125 的 LoRA 和 S3 六份策略、工作点核验成功。退出码 1；在拥有节点核对 boot ID 与 PID 2457607、2457609，runner/child 均已退出，无监控或排队。该次提交快照由 gpuq/source.json 绑定，具体位置见报告。NAS 保留原始预检及日志，Git 保存样本、设备回执、五臂实现、复算脚本、测试与报告。

全量 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 655 项，耗时 36.653 秒，日志 SHA-256 为 `e14e0974c8a9051de6b67f4e5942edba4181e3040d2ce7423dcb6649f59ce2b2`。[测试日志](../reports/v3_s5_latency/unittest.log)

预热、冒烟、600 次计时、盲封存、Pareto 与正式复算尚未完成。下一步需确定是否改变 24 GiB 硬件或选择器模型。若批准新口径，使用新 RUN、核对 ORT GPU provider 并重做常驻与显存冒烟，以 600 条真实轨迹、封存后零缓存对账及独立复算为验收条件。Table 6 / Figure 4c 仍缺实测数据。

## SymGuard S4 · CPU 终评已完成

主控 pengxingchen-91，分支 research/symguard-v3-20261216，起点 901c3ddd0e50761fc802fc5f1ccceab509c0f813。S4 读取 S1–S3 既有推理与工作点，来源运行和推理提交见下方各阶段。四份指定回执、S1/S2/S3 各 12/36/218 个绑定文件及 S3 策略源码在开封前校验通过。运行 `artifacts/runs/v3_s4_20261217T092526Z_pengxingchen-91`。本阶段全程 CPU，无新权重或模型推理。开封终评、姿态复算、独立复核及测试进程均已退出。

[终评 Tables 1–5 与误差分解](../reports/v3_s4_benchmark_eval/README.md) · [准确率、路由与配对区间](../reports/v3_s4_benchmark_eval/metrics.json) · [极性消融、角度及故障区间](../reports/v3_s4_benchmark_eval/supplement.json) · [15 个真实案例](../reports/v3_s4_benchmark_eval/qualitative_cases.json)。9,349 个代表题使用两套 P5 标签协议的唯一代表；六基准若限于 CrossConsensus 则为 9,096 题。89 个别名与代表标签不同，P5 保持 evidence_verified=false。两基座 Balanced 在 9,349 题相对 Direct 分别为 +8.54、+6.49 pp，CV-Bench 全集均退化，P5 双题未修复，180° 朝向故障仍导致约 46 pp 准确率损伤。Figure 4a 的原错修复与新增错误分别列出。

CPU 入口依次为 `v3_s4_evaluate.py --prepare / --score / --supplement`、`v3_s4_recount.py RUN`，完整命令见报告。[独立复算](../reports/v3_s4_benchmark_eval/independent_recount.json)核对 5,100 个逐种子准确率及 10 个代表性配对区间，tol=1e-12；85,374 次早退预测比较零差异。完整 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 651 项，41.697 秒。[测试日志](../reports/v3_s4_benchmark_eval/unittest.log)摘要 7989d519a4939eab345838b805994f52bcb2521577b4d3eea9442907b0ae20f2。[交付封存](../reports/v3_s4_benchmark_eval/seal.json)摘要 41af21cae72439bae5f0a97a3885b20aed160aee0c4b295ee736f67c39ab202a。

Git 保存紧凑报告、源码、测试、输入摘要。NAS 保留 S0–S3 所有冻结输入及 S4 生成的分母与几何逐题证据，中间索引及第一版复核也原样保留。跨非 NAS 主机需依各阶段 seal 转移完整预测与几何缓存；真实图及画布按案例路径和摘要定位。下一阶段按[路线图](plan/symguard_unified_perspective_reasoning_v3.md)开展 S5 常驻单卡、无缓存、同步墙钟延迟实测，验收 P50/P95、三级动作结构与调用开销；S4 的有效成本和节省率不能代替物理时延。S5 尚未运行。

## SymGuard S3 · 已封存

主控 pengxingchen-91，分支 research/symguard-v3-20261216，S2 起点 f82953686e37a8de48716e48ae95a8d042b0ceed。GPU 源 3948db6b418b27b18fff6e5b44436c5cf82d1250，CPU 策略与复算源码见 c46d4d692cdc22b83bae1c48018b893ce044c6d5。2026-12-17 UTC 单卡作业 20261217T053753Z-91-1d25e413，节点 93 / efc06db748fc / RTX 4090 / GPU-6f7e4165-29ee-384a-3134-27ff388f0a97，05:38:32 至 09:02:07，退出码 0；拥有主机上 runner 2437488 和子进程 2437490 均已退出。控制端 CPU 训练、开封复算、整套测试及监测均结束。

共享 NAS 运行目录 `artifacts/runs/v3_s3_20261217T053457Z_pengxingchen-91`。S2 两个基座、4B 三个部署适配器与 7B 一个部署适配器沿用冻结权重。各基座新增 4,322 条训练原图循环矩阵。公开 3DSRBench 三桶各 100 题，7 个条件共 2,100 个故障视图；训练与正式评测最大选项数为 4。六组策略各完成嵌套五折工作点选择，覆盖 4,322 条 OOF、9,905 条正式题、2,224 条 dev 额外视图及 2,100 条外部额外视图。盲预测封存后仅打开 MirrorQA dev，外部与 MirrorQA test 金标留至 S4。两份早期二维几何原型保存在同一运行目录，正式输入为 seal 绑定的 geometry2d.json。

[报告与复现](../reports/v3_s3_symguard_rl/README.md) · [盲封存](../reports/v3_s3_symguard_rl/seal.json) · [配对统计](../reports/v3_s3_symguard_rl/metrics.json) · [正式题路由](../reports/v3_s3_symguard_rl/routing.json) · [独立复算](../reports/v3_s3_symguard_rl/independent_recount.json)。封存 SHA-256 为 c5daddede385a5b980623d17868a5f83f80b3e1a7f0ecd9e540855fd1c8c57e7，绑定 218 个输入矩阵、工作点、策略权重、预测等文件；另绑定 S0/S1/S2 回执与正式源码。独立复算 SHA-256 为 01c7f53ba1f7347e500928f6ed1df849dd78f18656dad823a2c23054d1e0b2b4，逐题重放 556,530 个工作点决策，所有准确率与 2,000 次组配对区间复核通过（容差 1e-12）。Balanced 早退与完整实现零差异。4B、7B 在正式题已选三维动作中分别省去 7,992/20,426 和 9,876/23,004 次后验调用。OOF 对等预算候选的优势未在清洁 dev 复现，深度交换与错误框仍有显著实测损伤。

最终 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 645 项，31.829 秒，[日志](../reports/v3_s3_symguard_rl/unittest.log) SHA-256 为 16ddef03c74ccb885ea200bf67f1170fe0932a359d0605fc2695fdfc6789a3a9。Git 保存紧凑报告和索引；NAS 保存完整画布、逐旋转原始矩阵及折内/部署策略。跨非 NAS 服务器需按 seal 转移本次运行及必要的 S0/S1/S2 冻结工件，未上传大文件。下一阶段 S4 按[设计路线图](plan/symguard_unified_perspective_reasoning_v3.md)验证全部工件与分母后，在冻结预测上用 CPU 一次性开封评分；不得重新选工作点。

## SymGuard S2 · 已封存

主控 pengxingchen-91，任务分支 research/symguard-v3-20261216，S1 交接 b4f7a2f7。正式计算源提交 d924c14faf17da402b58d3a34e80f0684f2852b6，单卡 gpuq 作业 20261216T121318Z-91-3ca31d44 在节点 93 成功退出。完整运行目录为 `artifacts/runs/v3_s2_20261216T115733Z_pengxingchen-91`。所有 14 份正式适配器均有逐权重校验及重载前后全词表 logits；两基座各产生 4,322 条真实折外矩阵，四个部署种子各产生 9,905 条正式题及 2,224 条 dev 干预矩阵。

四参考系样本数为 2,247 / 900 / 900 / 275，共 1,206 条故障样本。五折分母为 852、865、878、867、860。2,246 个 R0 来源组，原生 2,247 张、派生 275 张拼图，评测交集与跨折像素交集均为零。实际机器派生标签 evidence_verified=false。训练输入与监督 SHA-256 分别为 c1e5971a93ffdf179134eabcff3cd179d726edcbcd6df57352fbc8607869a606 和 93ae863e1c79b7bf75b05b35fba1f8dbddc2c5ff601734adf7f7f3c692f278e5。最终清单名带 release；其余语料为筛选中间记录。首轮原型目录 v3_s2_20261216T115419Z_pengxingchen-91 仅有局部草稿画布。首次冒烟 20261216T120809Z-91-79698fec 的 7B 异长填充失败，修正后通过，所有冒烟权重均独立于正式训练。

[实测结果与复现命令](../reports/v3_s2_oof_dual_stream/README.md) · [盲封存](../reports/v3_s2_oof_dual_stream/seal.json) · [训练审计](../reports/v3_s2_oof_dual_stream/training_audit.json) · [开发集配对比较](../reports/v3_s2_oof_dual_stream/dev_metrics.json) · [独立复算](../reports/v3_s2_oof_dual_stream/independent_recount.json)。先封存全部正式结果，再打开 MirrorQA dev，外部测试金标保留至 S4。封存 SHA-256 为 6fb2ab34639d6b12469ebe025f7037f383e8288c78751ad4c2020a5e79626253。最终全套 TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v：Ran 637 tests in 29.500s，通过，日志 SHA-256 为 9abefac52fe9f743da170b31a76b65915b16ad76e4cccba7cffbb4b27039da60。

Git 保存脚本、协议、测试与紧凑验收报告。跨非 NAS 环境须转移本次完整 NAS 运行中的权重、输入与逐题矩阵，并核验 seal.json。正式计算及队列等待已结束。下一阶段 S3 只能使用按该封存复核通过的 OOF 特征训练路由器，并进行同输入、同预算的 Matched-CE 对照。

## SymGuard S1 · 已封存

主控 pengxingchen-91，共享 NAS 独立工作树 symguard-v3，分支 research/symguard-v3-20261216，S0 交接提交 504dddee。12,152 个公开 ID 在开封标签前冻结。9,731 个 S0 文件哈希、9,025 种解码 RGB，MirrorQA train 对所有入选评测图像的精确像素交集为 0。物理运行按文件哈希合并多题。深度别名已对照真实输出，其中 706 个可互换；每个输入的原始几何与题目词表均保留。

[协议、命令及样张说明](../reports/v3_s1_up_sympl/README.md) · [盲评封存](../reports/v3_s1_up_sympl/blind_seal.json) · [dev 诊断](../reports/v3_s1_up_sympl/dev_diagnostics.json) · [独立复核](../reports/v3_s1_up_sympl/independent_recount.json)。每个未微调模型覆盖 9,905 道 Direct 与 SymPL-Det。只开封 MirrorQA dev，MirrorQA test、P5 和外部基准维持 S4 一次性开封。下列结果为 dev 平均循环概率读出。

- Qwen2.5-VL-7B-Instruct，Direct / SymPL-Det / UP-SymPL 画布分别为 258/556、260/556、255/556。
- Qwen3.5-4B，Direct / SymPL-Det / UP-SymPL 画布分别为 308/556、263/556、244/556。

运行位于 artifacts/runs/v3_s1_20261216T051701Z_pengxingchen-91。原始图与模型引用 S0 文件清单，R2/R5 局部观察沿用其盲封存。完整深度、后验、画布和逐旋转分数保留于 NAS。Git 保存发布报告、12 张样张与测试日志，完整运行跨非 NAS 环境需转移。实际 GPU 作业均已成功退出：

- Qwen2.5-VL-7B-Instruct：20261216T073931Z-91-31fffb39，节点 efc06db748fc，源码 0f14e242fedc70d449670e5a5023bf8f8d051642
- Qwen3.5-4B：20261216T092940Z-91-ac894e90，节点 efc06db748fc，源码 fa8387bf49209f53b33587e2edcad9ce68a8b250
- extract：20261216T051701Z-91-4846b114，节点 efc06db748fc，源码 801bce791ae865620a8c3b96087874b08f648aa2
- supplement：20261216T071819Z-91-8d927b7b，节点 efc06db748fc，源码 d6c4cced772b63a76238e92ea435cd1383a8698d

两个早期启动 20261216T051354Z-91-eea7c12b、20261216T051514Z-91-c2c972f0 因 CUDA 动态库与 Python 导入路径退出；没有合入其推理记录。RTMW 的 CUDA 运行时为首个尝试目录中的 ONNX Runtime GPU 1.20.2。控制端依赖检查通过。全套 TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v 通过 631 项，日志 SHA-256 25234d36722d50d705004e9115f862c3b4661512a6966822813d647dc92a13ea。发布回执 SHA-256 fe9cc2e20144afa93558000dc5d9771110296b98dc33e09428fe6e09fb9bc379。计算与队列监测均已结束，推送结果另见交付消息。

下次按[设计路线图](plan/symguard_unified_perspective_reasoning_v3.md)进入 S2，仅以 MirrorQA train 2,247 条及其无泄漏派生视图建立五折训练，验收须验证 OOF 与来源组隔离，继续保护外部金标。

## SymGuard S0 · 已封存

2026-12-16 UTC，主控 `pengxingchen-91`，工作树 `/root/nas/spatialframe_tasks/symguard-v3`，分支 `research/symguard-v3-20261216`。从 `6d0359d53dd89182a50460da5e24c1f0ab5c629b` 创建；[设计](plan/symguard_unified_perspective_reasoning_v3.md)与主仓原件 SHA-256 一致。冒烟源提交 `6eedae52160aa42de6c9a15716dfa7959a0df8be`，单卡任务 `20261216T041852Z-91-5b06c5ad` 在节点 93 成功退出。阶段交接提交另由 Git 分支定位。

五大基准及 P5 补充协议生成 26,644 对公开与密封记录。[S0 报告](../reports/v3_s0_readiness/README.md)给出所有分母、可计分口径与实测几何。[独立复算](../reports/v3_s0_readiness/independent_recount.json)记录 R0 五折、FlipEval 配对、COMFORT 轨迹和全局像素交集。3DSRBench 与 CV-Bench 分别有 9 与 1 张图像与 MirrorQA train 重合，按照来源组分别排除 20 与 1 题后，所有已收录评测集的剩余精确像素重叠均为 0。P5 两个协议之间重叠 270 张。

共享资产为 `/root/nas/datasets/spatial_benchmarks_v3/v1` 与 `/root/nas/model`。公开输入、金标、图像及原始归档分别存储。九套 Hub 来源的修订与逐文件摘要见[就绪回执](../reports/v3_s0_readiness/readiness.json)。Git 保存代码、协议、测试日志及封存摘要；公开模型和外部基准可按锁定版本重建，历史 MirrorQA/P5 源材料沿用 R0 的 NAS 路径。Conda 环境为 spatialframe，torch 2.5.1+cu121、transformers 5.6.0.dev0，本轮只安装 pyarrow 25.0.1，pip check 通过。接收期间发现一次断点下载可留下长度正确但摘要错误的分片；最终复算从磁盘重新读取全部固定文件校验 SHA-256。

`TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 613/613。[封存回执](../reports/v3_s0_readiness/seal.json) SHA-256 为 `f3523f79fe9923fa4a4eb22bb77c32d0397fab2ec0dbd0341e775a133ef33435`。本阶段模型下载、推理及复算已退出。下次续接进入总案 S1，基于本次排除清单实现确定性 SymPL 基线与姿态融合画布；验收按[总案阶段路线图](plan/symguard_unified_perspective_reasoning_v3.md)执行。

## ACL 匿名论文终审定稿及主仓归档

2026-12-15，主机 `pengxingchen-91`，共享 NAS 任务分支 `research/ag-agent-v2-20261213`，源提交 `6945b665794aeb2aacd318c324c099238d013860` 加上上一阶段待审论文工作树。主控完成 15 页视觉终审并批准两份历史指标；本轮仅 CPU 构建与归档。各实验运行身份与来源提交沿用下方 R5/R6 交接。没有待续作业或 GPU 等待。

[定稿 PDF](../paper/acl_frameguard_v2/main.pdf) 共 15 页，结论末词在第 8 页 80.12% 页高，Limitations 与 Ethics Statement 从第 9 页开始。第 2 页的 specifically 整词排印，Figure 1 已抽检 Call / Skip 分支。表 3 追加两项历史端到端更新，翻转按各自三个种子汇总，区间来自各自的原始配对统计。重建需要相邻 NAS 工作树的 Fallback 指标；准确路径与命令见 [归档说明](../paper/acl_frameguard_v2/README.md)。[核验回执](../paper/acl_frameguard_v2/paper_audit.json) 记录两份来源哈希、1,309 个独立核对数值、视觉签核及空待审列表。

四步编译后再运行一次 pdfLaTeX 稳定行号。未定义引用、未定义交叉引用、Overfull hbox 均为零。PDF SHA-256 为 `8c5c10f26d3b04067bc4cb32ee2120eb2d564b30dd5ceaeaa5e275fd367d365a`。150 DPI 预览在本机 `/tmp/acl_frameguard_preview/page-01.png` 至 `page-15.png`。全仓 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 608/608（28.415 秒），日志 `/tmp/frameguard-acl-release-suite.log`，SHA-256 `21f1962524c2771de17e832fccac60f8046c515a446ac2d6681d92d238e4a8d9`。

主仓 NAS 归档 `/root/nas/spatialframe/docs/paper_acl_frameguard_v2/` 含 39 个与任务仓逐字节一致的文件，已在主仓现有索引末尾追加入口。主仓归档和索引留在工作区。交付分支的远端提交号见发布回执；后续抽检可对照上述 PDF 摘要及分页。

## R5 独立盲评及 R6 单卡延迟、论文图表验收完成

2026-12-15 UTC，主控 `pengxingchen-91`，共享 NAS 分支 `research/ag-agent-v2-20261213`，起点 `07a90d21`。
R5 运行于 `artifacts/runs/v2_r5_20261214T142336Z_pengxingchen-91`，推理提交 `77e4f686`，作业 `20261215T004040Z-91-cef8198d`，节点 93 / NVIDIA GeForce RTX 4090。710 条本地观察，0 新 API。4B 和 9B 的基线及三个种子前向均已封存。独立核对 26 张分组表。

在 4B Circular 下，CrossConsensus 采用 Body 174、Screen 283、双题 121 个单位；云端同题覆盖 143、228、101；P5-312 三项分母均为 312。
全分母双题全对率 SFT-Cyclic 41.32%、Local R2 35.26%、Local RL-High 35.81%。配对区间和三张核心表见 [R5 报告](../reports/v2_r5_blind_consensus/README.md)。P5 为机器共识标签，evidence_verified=false。

首个串行作业在 R5 独立复算后，因隔离工作树的相对 dev 路径解析失败退出。首个 R6 目录 `artifacts/runs/v2_r6_20261215T004006Z_pengxingchen-91` 保留原样，仅有 sample.json。修复使用同一份有 SHA-256 绑定的 NAS 数据；R5 已开封，后续只测 R6。

续跑作业 `20261215T020628Z-91-dd6cbc52` 在 93 / RTX 4090（GPU-30ba5def-20b3-b395-1bf8-b7b9fe24f44f）上完成首种子的 SFT-Cyclic 与 R2 两组，随后加载 RL-High 的 9B Selector 时 GPU 剩余 13.28 GiB，另一个进程占用 9.13 GiB，作业 OOM 退出。原目录 `artifacts/runs/v2_r6_20261215T020538Z_pengxingchen-91` 保留 200 条未封存试验，SHA-256 `28890f4d117a78491b62c19ef60c8912157607798e582fb0f3010bfd31582d1d`，未计入正式结果。

第二次 R6 实测作业 `20261215T024921Z-91-3f615fb6` 在 93 / RTX 4090（GPU-d2d54913-7f65-29c5-5092-782c4eedeef9）经正常分配后，末组加载 9B 时另一进程占用 16.76 GiB，剩余 5.65 GiB。02:55–03:41 UTC 的 1,100 条未封存记录保存在 `artifacts/runs/v2_r6_20261215T024915Z_pengxingchen-91`，试验文件 SHA-256 `b4d299c7f37d83dbdddfdf8fa13a64f3ef0e69c9be904d788f016ecccc5b54c5`。

作业 `20261215T034228Z-91-7a971361` 排队期间未分派、未运行，目录 `artifacts/runs/v2_r6_20261215T034221Z_pengxingchen-91` 仅含公开清单。为部署计时窗口外的显存争用恢复，先核对并替换了这一个等待中的 3090 专项作业。

R6 运行于 `artifacts/runs/v2_r6_20261215T040608Z_pengxingchen-91`，推理提交 `c818179afc95db068f5b036a637d81b01a3cd3ca`。续跑作业 `20261215T040715Z-91-7b088a31`，节点 93 / `efc06db748fc`，设备 NVIDIA GeForce RTX 4090（GPU-5c90dcaf-9b61-c9c1-a12e-017bb681f368）。各作业的源码快照、命令、进程身份、分配与退出回执位于 `/root/nas/experiments/gpuq/<job_id>/`。作业已退出，主控轮询结束。

四个策略各 300 条同步墙钟实测，逐策略、逐种子从原图重算；跳过工具的观察及后处理耗时均为零。模型初始化与换阶段在计时区间之外。

| 策略 | 调用 / 300 | 均值（秒） | P95（秒） | R2 相对加速 | 正确率 |
|---|---:|---:|---:|---:|---:|
| SFT-Cyclic | 0 | 0.311 | 0.447 | 5.38× | 62.33% |
| FrameGuard-Local-R2 | 300 | 1.672 | 2.775 | 1.00× | 73.33% |
| RL-High | 223 | 1.679 | 3.137 | 0.996× | 73.33% |
| RL-Balanced | 161 | 1.433 | 3.235 | 1.17× | 72.33% |

共核对 11,202 个跨格式数值单元，六表三格式及两张 300 DPI 图。主控单测 `Ran 605 tests in 33.370s`，全部通过。[实测报告](../reports/v2_r6_latency/README.md) · [论文包及适用范围](../reports/v2_paper_final_bundle/README.md) · [验收回执](../reports/v2_paper_final_bundle/bundle_audit.json)。

主控另由原始记录核对 1,200 个唯一轴、逐题分项总和、调用、正确率与分位数。队列原包保存在成功 RUN 的 `queue_bundle/`；发布版补入中文核心结果，并采用 LF 序列化 CSV。两版的 18 张表逐单元相同、两图逐像素相同，发布版另行通过封存审计。保护工作树 `ag-agent-paper-v1`（bb1e354f）与 `native-joint-evidence-v1`（50753737）均已只读检查，状态干净。

| 身份 | SHA-256 |
|---|---|
| R5 前向清单 | `2816874c3d37c897669e52ea6bdac9d7423ff657b02540e050deb02a30bdec5f` |
| R5 盲封存 | `2ebb0a584561009c2601e1668757aaf8e9b063d25f14470bc56d5f1c4b0abd2e` |
| R5 metrics | `9371c8fd6726514f3d2f2d9d9ac9016aca4263ce26bc6cccbf855e19c0a9f11b` |
| R5 独立复算 | `70f42959dc30f738777ea5939abca78ec03b0b6ec0ef1836a4b578196fd98837` |
| R6 样本 | `af29724863e9967e7fa792f57e42a516a74f3cc2a724fe1247886d0d2a8c2027` |
| R6 逐题试验 | `216e60209c03bb2bc3ff6af05a45f8fcff1d21ca83e727edbe3d875dd3f1e3cd` |
| R6 metrics | `9d57fc8741cdb16a2996d1a320885fb845a93ec42be5de3fd328664531465bdf` |
| R6 封存 | `ec2cb8ea5fabbddd414bcb9b026a1055f855039fb0bb6695ba7fcb593e881efa` |
| 论文包封存 | `ee1276695d6ca6e2d4e017fb7d19a6a380bd69fc549d318b5af3530bd14a4349` |
| 论文包审计 | `a8609258a7208a0e9443c3f157b189386fe38b319a298781feb24fae0f562114` |
| 全量单测日志 | `fe1663fe0b01fe5481bf0c77d47115c4e7a1e3c5f4dc9432582d933754334ce3` |

Git 保存紧凑报告、收据、代码和图表；NAS 保留逐题试验、盲预测及冻结权重。后续复核可用 R6 运行目录作为参数运行 `scripts/v2_r6_verify_bundle.py`。

## R5 参考系预审修订与 R6 CPU 管线交接

2026-12-14 UTC，主机 `pengxingchen-91`，共享 NAS 分支 `research/ag-agent-v2-20261213`，修订基点 `ddb4f4c1540fba2f6ba2516afa0e97498a52ef5f`。R5 为 `ready_blocked_on_gpu`，R6 为 `cpu_pipeline_ready_gated_on_r5_and_gpu`。R0–R4 封存未改。UTC 15:28 单次 gpuq 快照中，91/188/93 三个调度节点的 15 张卡空闲数为零。新增作业、GPU 前向与 API 请求均为零，无等待进程。CPU 抽样和测试已退出。

R5 继续使用 `artifacts/runs/v2_r5_20261214T142336Z_pengxingchen-91/public_manifest.json`。原始观察并存 anatomy 与 screen_side。R5 Local R3/R4 根据题干和选项投影候选。此源码基点的 R1 没有 SCREEN_DEADZONE 符号，故 0.02 作为本轮明确指定的 R5 候选投影半宽记录。新 worker SHA-256、上游模型与协议见 [R5 协议](../reports/v2_r5_blind_consensus/protocol.json)。异侧双题、死区及端点均通过 CPU 回归。

R6 已生成 [100 题公开清单](../reports/v2_r6_latency/sample.json)，NAS 运行目录 `artifacts/runs/v2_r6_20261214T152949Z_pengxingchen-91`。文件 SHA-256 `af29724863e9967e7fa792f57e42a516a74f3cc2a724fe1247886d0d2a8c2027`，有序 ID SHA-256 `b86e325f1bbabf4f21a1a36da6be4156ed60cd6abcd21f17e982d71ba41e5f20`。从已认证的 556 道 dev 题按参考系和类别分层，用最大余数配额及种子 20260920 冻结。该划分全部解析为 Body，本次抽中人物 65、动物 35。四个策略各 300 次物理试验均待实测。单卡 24 GiB 路径在 Call 内换入 9B selector 再换回 4B，两次传输均计入系统墙钟；加速比以 100% Call 的 R2 为基准。

CPU 夹具在 /tmp 出包并核对六表、三种格式、双图、0.01 pp 篡改和回执篡改。正式入口因缺 R5 metrics 显式退出，尚无论文终版包。全量命令 `TMPDIR=/tmp PYTHONPATH=src:scripts conda run -n spatialframe python -m unittest discover -s tests -v` 通过 603/603，详见[日志](../reports/v2_r5_blind_consensus/unittest.log)。

下次先按 [R5 续跑入口](../reports/v2_r5_blind_consensus/README.md) 在空闲卡完成前向、封存、开封、独立复算。R5 回执通过后，在单张已分配的 RTX 3090 环境中，以项目根目录、spatialframe Python、`PYTHONPATH=src:scripts` 执行下列命令。前两阶段均有封存的全量记录后才发布终版表图。中断的实测目录保留，重新 prepare 新的 UTC/主机目录后完整重跑。

```bash
run=artifacts/runs/v2_r6_20261214T152949Z_pengxingchen-91
python scripts/v2_r6_latency_probe.py measure "$run"
python scripts/v2_r6_build_paper_bundle.py "$run"
python scripts/v2_r6_verify_bundle.py "$run"
```

验收核对 1,200 条试验的 ID、种子、真实调用与端点，逐格式复核源数值、封存链和 bundle_audit.json，再核阅 R6 阶段其余因果干预要求。

## R5 CPU 管线与公开清单已就绪，待一张空闲 GPU

主控 pengxingchen-91，分支 research/ag-agent-v2-20261213，源码基点 cefc08ff。正式运行 `artifacts/runs/v2_r5_20261214T142336Z_pengxingchen-91` 当前只有 public_manifest.json，SHA-256 为 `188e8398bee1c9b8d43d2d6ce1cbe424459aa865b5ff103c3e65a2985e2ca303`。公开草稿 400 图 / 800 题，与 5,853 张历史图零重叠；双基准并集 378 图 / 710 题，已有原图覆盖 312 / 624，全候选增量原图仍须前向 88 / 176。R0–R4 指纹及代码快照见[协议](../reports/v2_r5_blind_consensus/protocol.json)。

全套 unittest 598 项通过。91、188、93 共 15 张显卡均繁忙，本任务未提交作业，准备进程与单测均已退出，0 GPU 等待进程、0 新 API。R5 未完成，P5 标签保持封闭。按 [R5 续跑命令](../reports/v2_r5_blind_consensus/README.md) 启动单卡前向，随后校验两个全分母与历史云端覆盖对照、盲封存、逐种子翻转与独立复算区间。

## R4 双轨 CPU 仲裁训练、三种子盲评及独立复算完成

主控 `pengxingchen-91`，共享 NAS 分支 `research/ag-agent-v2-20261213`，训练源码基点 `1a2bcf2a`，实际入口 SHA-256 见[协议](../reports/v2_r4_frameguard_rl/protocol.json)。运行 `artifacts/runs/v2_r4_20261214T063546Z_pengxingchen-91` 完成 prepare、blind 和独立 recount；更早的空目录 `v2_r4_20261214T063348Z_pengxingchen-91` 为训练姿态仅覆盖四选动物时的准备失败，未训练或评分。三份 R3 与 4B 上游均冻结，0 GPU、0 新外部 API。训练 2,247 题、每种子每轨额外 561 个故障视图，五折选点。dev 556 题四条件与 test 1,107 题共 30 份盲预测，封存 SHA-256 `244cdd42b5c55b206c78aa7254b7d5b91b19128c4a0012721e96e29709bab352`。36 份策略权重、6 份 OOF 记录及盲预测保存在该 NAS 运行目录，逐文件指纹见[封存](../reports/v2_r4_frameguard_rl/seal.json)。

清洁 test 高准 RL 相对 CE：Local +0.72 pp、Hybrid +1.75 pp；相对硬规则 +0.06 pp（区间跨零）、−1.93 pp（区间全负）。故障条件相对硬规则有增益，未达到双轨清洁精度全面胜出目标。完整正负分项和预算偏移见[报告](../reports/v2_r4_frameguard_rl/README.md)。独立复核 78 张分组表、30 个工作点；全套 unittest 594 项通过。训练、盲评、计分已退出，无占卡或等待作业。下一步由研究负责人据区间及调用预算核阅 R4；本次仅授权 R4，未启动 R4b、R5 或 R6。

## R3 三种子微调、双轨盲前向及独立复算完成

主控 pengxingchen-91，分支 research/ag-agent-v2-20261213。节点 93 作业 `20261213T175951Z-91-ac425705` 已成功退出并释放 GPU。源码起点 3a10304b，推理完整快照 `/root/nas/experiments/gpuq/20261213T175951Z-91-ac425705/source.json`。运行目录 `artifacts/runs/v2_r3_20261213T175950Z_pengxingchen-91`。每种子 4,494 次监督更新；train/dev/test 的 2,247/556/1,107 题完整封存。盲封存 SHA-256 为 `2af3bcb542c1313757b7297bb78aa916a90f69902b0b3ef821b19408ce3416e1`。五折训练门禁 **No-Go**。独立核对 192 张整数表与 30 个门控拟合；Ran 589 tests in 28.501s，0 失败、0 跳过。权重和明细位于 NAS，Git 保留紧凑指标和回执。下一步核阅 [R3 报告](../reports/v2_r3_evidence_sft/README.md) 与同目录封存，本作业仅执行 R3。

## R2 全量盲评与独立复算已完成

主控 pengxingchen-91，分支 research/ag-agent-v2-20261213。推理基点 173c009b 及源码快照见 [status.json](../reports/v2_r2_local_stack/status.json)；主控已独立重算三种子均值及其区间。93 节点单卡作业 20261213T150952Z-91-f3bf0177 已成功退出，主控依次完成 seal、grade、独立 recount。运行目录 `artifacts/runs/v2_r2_20261213T150950Z_pengxingchen-91`，三划分 2247/556/1107 条观察，18 份盲前向，0 外部 API，0 格式错误。封存 SHA-256 为 `bb7ab5cc5a1c6c1553519a734ff66955b1065dc4ac61ec976e3c3f982a935072`。两规模的分题型准确率、来源配对区间、计时及历史暴露见 [正式报告](../reports/v2_r2_local_stack/README.md)。全测 584 项通过。完整运行及模型在 NAS，Git 保留紧凑指标、封存和独立回执。下一步为核阅 R2 结果。

## R2 部分实现，等待一张空闲 GPU

2026-12-13，pengxingchen-91，分支 research/ag-agent-v2-20261213，代码起点 86b4d509。共享 AP-10K 权重已固定，RTMW 跨机副本哈希一致。训练题 CPU 探针严格加载动物网络并产出 1 个主体与 7 个局部候选。全量 unittest 578/578 通过。首次 93 节点探针在清单就绪前退出，第二次作业超过等待时限已撤销，0 活跃任务。运行 v2_r2_20261213T133615Z_pengxingchen-91。实际覆盖、两份队列快照指纹、权重、失败与历史暴露见 [R2 交接](../reports/v2_r2_local_stack/README.md)。

正式观察 0/2247、0/556、0/1107，尚未校准、三种子前向、封存或评分。下次从新运行目录开始，先完成真实 9B 选框探针，再验收三划分、两个规模、三个种子的完整回执、无缓存系统延迟和独立复算。仅 R2。

## R1 已按授权分母完成开封、独立复算及全测

2026-12-13，主机 `pengxingchen-91`，分支 `research/ag-agent-v2-20261213`，开封基点 `01f06066`，盲预测源码基点 `cc494e04`。复用 NAS 上最终快照 `artifacts/runs/v2_r1_20261213T123927Z_pengxingchen-91/`，原始封存 SHA-256 为 `539dc02c41e0a9b3d941bcbde7ce4b890a8604ea1e848fec87816a043811bf0f`。CPU 评分、复算和单测均已退出，0 GPU、0 外部模型 API，无等待任务。全量 unittest 573/573 通过，0 失败、0 错误、0 跳过。评分文件 SHA-256 为 `a2a5b510b5b7505dfab768f0fc21023fcc9a411d0d7e6c481b2b4e3c93053a2d`。运行命令、完整表、来源簇区间与原始资产指纹见 [R1 报告](../reports/v2_r1_dual_frame/README.md)。

14 个基准均按 4B、9B、三个种子复算 Vanilla、Circular、配对转换和 CI。官方 dev/test 逐循环等同 Init；P5-312 两题全对率相对 Init 分别提高 28.95、28.42 pp。共识身体 143/174、画面 228/283、完整对 101/121；各集合缺失 ID 与全部 176 个候选缺失题号见 [metrics.json](../reports/v2_r1_dual_frame/metrics.json)。本阶段交付范围已完成。后续 R5 对 88 张缺图补齐物理前向并封存后，方可计分共识全集 174 / 283 / 121。

## R1 部分交付：官方逐循环零变化，P5 全分母缺少封存输入

2026-12-13，主机 pengxingchen-91，分支 research/ag-agent-v2-20261213，源码基点 cc494e04996df893d17097813f78e5a0e4d59a20。R0 用本机 /tmp 和显式 PYTHONPATH 补测 567/567；R1 全测 573/573。两次均零失败、错误和跳过。最终 CPU 运行 `artifacts/runs/v2_r1_20261213T123927Z_pengxingchen-91/`，盲封存 SHA-256 为 `539dc02c41e0a9b3d941bcbde7ce4b890a8604ea1e848fec87816a043811bf0f`。三次早期开发重放（UTC 12:32:29、12:34:34、12:37:32）保留在 NAS，正式交接使用上述最终快照。零新 GPU 前向、零外部模型 API。盲预测、覆盖检查及独立复核已退出，无 GPU 等待。命令、输入指纹、存储位置和历史命中数见 [R1 报告](../reports/v2_r1_dual_frame/README.md)。

556 dev 与 1,107 test 在双规模三种子下逐循环等同 Init。P5 原始前向覆盖 312/400 张候选图；animal4 的 72 张小于 R0 Screen 要求的 78 张。实际缺失共识题数须取得无答案索引后才能准确统计。全域金标保持关闭，各 P5 基准和来源 Bootstrap 未计分，R1 尚未通过全规模验收。接手时先补齐缺失的已封存前向、公开工具与冻结路由回执，或由负责人变更评测分母。验收为完整成员覆盖后重新封存，独立核对全套命中及 CI。当前仅授权 R1。

## R0 已封存并独立复算，全绿验收待完成

2026-12-13，主机 `pengxingchen-91`，分支 `research/ag-agent-v2-20261213`，基点 `bb1e354fa8843e71c691602ca72342d3d3076e20`。CPU 建档与复算已退出；本次无 GPU、外部付费 API、评测或训练任务。运行目录 `artifacts/runs/v2_r0_20261213T062512Z_pengxingchen-91/`，两份封存的 SHA-256 均为 `65d88345b502ed724d2774f4d80fc1efb71cdc0c313a5bb3b773ba59c17c188a`。源资产、脚本身份、输入输出与复核命令见 [R0 报告](../reports/v2_r0_readiness/README.md)。

五折 450 / 450 / 449 / 449 / 449；Body 174、Screen 283、完整配对 121。逐题核验以及历史图和官方划分隔离通过。全量单测 561/567 通过，6 项 NAS 临时夹具错误，0 跳过。下一步是解决测试临时目录的文件系统要求，按原命令重跑至 567/567，交由独立验收。当前仅获授权 R0。

## P6 已交付，P6c 三个种子共 900 条实测通过独立复算

2026-12-11，北京时间。分支 `research/ag-agent-paper-20261207`，主机 `pengxingchen-91`。P6a、P6b 和 P6c 的[完整报告](../reports/paper_p6_mechanisms/README.md)已生成。P6c 每个策略覆盖同一批 100 道开发题和三个种子。Always-Skip、Always-Call、Balanced-Pareto 分别答对 208、247、245 次（各 300 次），每题平均耗时分别为 0.82、37.51、25.54 秒。Balanced-Pareto 相对 Always-Call 每题平均节省 11.97 秒，来源配对 95% 区间为 6.73 至 17.02 秒。

前两种子沿用连续实测封存。末种子 `20261127` 按已登记的协议修订采用两个片段，前 78 题和后 22 题均有三个策略的完整记录。后 22 题由作业 `20261211T032546Z-91-88135fc1` 在同一张 3090（GPU 1）上一次补齐，容器 PID 1342225，宿主机 GPU 进程 PID 79123。补测从启动到退出共 25 分 58 秒，含初始化 39.34 秒。新增 71 次 HTTP 请求，全部返回用量，共计 161,418 输入和 60,601 输出 token。队列退出码为 0，GPU 已释放，本任务的采样和交付会话均已结束。[续跑记录](../reports/paper_p6_mechanisms/resume_execution.json)

独立核对了 900 条实测、300 次冻结路由决定和 1,756 次原始 HTTP 尝试。858 次请求归入正式测量，另有 898 次归入中断开销。全套 unittest 共 564 项通过，0 失败，0 跳过。NAS 原始运行位于 `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/`。P5 交付提交 `9e66734f`，本次补测源码 `01e739a0`，分段核算源码基点 `e512de98`。最终报告清单 SHA-256 为 `cef2be8dec3d6437ebe160f989be8d91d1f617a07f8cded369902ca6709aaeaa`。运行封存见 `seal.json`，远端交接记录见同一 NAS 运行目录的 `question_resume_v1/handoff.json`。本阶段实测和复算均已完成，可直接使用封存结果撰写论文。[请求核算](../reports/paper_p6_mechanisms/systems_cost_recount.json) · [报告清单](../reports/paper_p6_mechanisms/manifest.json)

## P6c 末种子获准按题续跑，已锁定前 78 题

补测使用已推送源码 01e739a0，主机 pengxingchen-91、GPU 1、容器 PID 1342225，作业 `20261211T032546Z-91-88135fc1`。进程外采样由 tmux `p6-question-observe` 写入 `question_resume_v1/telemetry/`。新进程从全局索引 78 开始，测量和请求保存在 `question_resume_v1/attempts/0001_20261211T032546Z-91-88135fc1/raw/`。各题三条已写入的记录可从首行顺序独立验证。

2026-12-11，pengxingchen-91，分支 research/ag-agent-paper-20261207，修改基点 c0f076a7。采用经确认的[末种子分段协议](../reports/paper_p6_mechanisms/protocol_amendment.json)。已锁定旧作业 20261210T234722Z-91-f0d3ad49 的前 78 题、234 条实测，核对对应 HTTP 尝试、已封存的另外两个种子及推理时的路由动作。第 79 题的旧部分记录归入额外开销。续跑入口 `scripts/paper_p6_resume.py` 仅按冻结顺序补题，各题三种策略写齐后才推进；实际重启、各段初始化及重复请求单列。锁定记录与新物理尝试存入原 P6 运行目录的 `question_resume_v1/`。登记时尚需 22 题，最终交付按分段方法注明。

## P6c 此次重跑已中断，宿主机 PID 与过程日志已核对

2026-12-11，北京时间 11:12:23。91 号主机的种子 20261127 在第 29 题标记图复核阶段收到 SIGKILL。已跑完 28 题的三种策略，共 84 条。68 次独立采样覆盖启动到队列释放，终止前约 6 秒 GPU 1 空闲 10,460 MiB，系统和容器 OOM-kill 计数全程无增量。驱动和平台均报告宿主机 PID 4186531，容器 PID 1335347。工作与监控会话均已退出。[本次过程与开销](../reports/paper_p6_mechanisms/rerun_20261211T023829Z-91-cbf5e417/README.md) 收录时间线、逐次采样、回执核算和文件指纹。新增 91 次请求尝试、89 份用量回执记录了 210,240 输入和 66,927 输出 token。分支 research/ag-agent-paper-20261207，推理源码 87fde899，启动交接 114cb89c，全套测试 560 通过。正式进度 600/900，第三种子仍缺一次完整封存；待用此次宿主机 PID 与 UTC 03:12:23 的日志匹配终止事件。

## P6c 末种子新一轮实测与过程记录

2026-12-11 10:38（北京时间）在 pengxingchen-91 重新提交种子 20261127。分支 research/ag-agent-paper-20261207，推理源码 87fde899。队列作业 `20261211T023829Z-91-cbf5e417` 在 GPU 1（RTX 3090）上分配单卡，推理进程 PID 1335347。启动前已核对原协议、推理源码和两个完整种子的封存。末种子从冻结的第 1 题开始，目标 100 题 × 3 策略。题级计时、HTTP 请求与退出状态保存在 `artifacts/runs/p6_20261210T142009Z_pengxingchen-91` 的 `live/20261127/queue_20261211T023829Z-91-cbf5e417/` 和对应的 allocation、resources 与 exit 文件。

本次另设进程外采样（tmux `p6-attempt-sampler`），每 30 秒记录已完成条数、工作进程 RSS、GPU 显存与 GPU 报告的 PID，以及系统和容器 OOM 计数。记录目录为运行根目录下的 `process_logs/20261211T023829Z-91-cbf5e417/`。交付会话 `p6-attempt-delivery` 在第三种子封存后执行 900 条汇总、独立复算和全套测试。中断尝试单列开销并保留原始记录。

## P6c 末种子终止源排查，待宿主机日志归因

2026-12-11 在 pengxingchen-91 核对运行回执、部署的队列代码及只读数据库。10:02:53.678（北京时间）客户端开始标记图复核请求，1.088 秒内父进程已取得推理 PID 1326900 的 SIGKILL 退出状态，随后启动器以 1 退出。已排查本机 gpuq 的取消、超时和事后清理路径，容器 OOM-kill 计数为 0。六次中断均发生在请求结果落盘前，完整运行中 API 耗时占 92.69%。目前缺少发送者或宿主机回收事件的记录。[终止来源排查](../reports/paper_p6_mechanisms/termination_20261211.md) 给出三次末种子的时间与身份，以及宿主机的只读取证窗口。本次核查基于 0b7de1ec，仅涉及文档和现有回执，新增付费请求为 0。正式进度仍为 600/900 条。

## P6c 本次重跑结束，第三种子未封存

2026-12-11 10:02:54（北京时间），种子 20261127 的工作进程 1326900 在完成 29 题、87 条实测后收到 SIGKILL（−9）。第 30 题 Balanced-Pareto 的最后一个请求落盘为 `in_flight_unknown_cost`。所有已完成记录的顺序、29 个路由动作和原始 HTTP 用量已复核。本次 85 次请求尝试，83 份用量回执，197,498 输入和 71,848 输出 token，含未完成题的请求。末次采样 RSS 2,305,816 KiB，cgroup OOM 与 OOM-kill 计数为 0。当前容器无法读取宿主内核日志，信号来源待查。队列已释放 GPU 1，交付会话和本次工作进程均已退出。

分支 research/ag-agent-paper-20261207，主机 pengxingchen-91，启动源码 749a0257，启动记录 f528056d。封存结果仍为 2/3 种子、600/900 条。本次部分测量文件 SHA-256 为 `7a10dbf4d22878fa9a1c7770031599792cd0be25b4817306a3b1d50daa74132f`。全量 unittest 560 通过、0 失败、0 跳过。[本次审计](../reports/paper_p6_mechanisms/rerun_20261211T013058Z-91-6085ae15.json) 保存 NAS 运行目录、各项 SHA-256、正式种子的封存凭证和六次中断的累计开销。下一步先按主机时间和 PID 核查宿主内核及调度日志；一次付费重跑授权已用完，第三种子完整实测和 900 条总表仍待交付。

## P6c 末种子已获准完整重跑一次

2026-12-11，主机 pengxingchen-91 从同一冻结样本的第一题重新运行种子 20261127。启动源码为 749a02579319263ad48f86fc9817306e40e76f53，分支 research/ag-agent-paper-20261207。单卡队列作业 `20261211T013058Z-91-6085ae15` 已取得 GPU 1（RTX 3090），工作进程 1326900。启动器核对了协议、推理程序和前两个种子的封存指纹。新回执写入 `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/live/20261127/queue_20261211T013058Z-91-6085ae15/`。同级运行根目录的 allocation、resources 和 exit 记录用于核对设备与进程身份。交付会话 `p6-rerun-delivery` 在队列成功后汇总 900 条测量，执行独立复算、全量测试并交接。若队列报告失败，保留本次记录并核算实际用量；本次授权限一次完整重跑。

## P6a/b 已交付核验记录，P6c 第三个种子待稳定窗口或协议决定

2026-12-11，主机 pengxingchen-91，分支 research/ag-agent-paper-20261207，末种子独立作业启动时的源码提交为 f5ba6f85，作业交接提交为 82e74626。最后一次作业 `20261210T234722Z-91-f0d3ad49` 的 20261127 工作进程 1313864 在第 235 条后以返回码 −9 退出。该尝试逐题文件 SHA-256 为 `c0346b9304b1aae8441293d5aa7fed2fc8b90ff04b078efbabc5c7dbfd128f1f`。最后一条已写入的内存记录为 RSS 2,348,928 KiB，容器 OOM 计数为 0。队列已释放 GPU；本任务控制与交付等待进程均已退出。

[阶段核验记录](../reports/paper_p6_mechanisms/checkpoint_20261211/README.md) 保存了已独立复算的 P6a/b 结果、600 条正式实测的封存指纹，以及所有未封存尝试的额外开销。五次中断留下 976 条部分记录、943 个 HTTP 尝试，931 份回执报告了 2,179,175 输入和 939,828 输出 token。600 条正式记录来自 20261125 与 20261126 各自一次完整运行。当前工作树全量 unittest 共 560 项，560 通过、0 失败、0 跳过。结果归档在 `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/`。

第三个种子的两次独立尝试分别在第 204、235 条中断。目前等待对稳定运行窗口、再进行一次有额外 API 支出的完整运行，或重新预注册固定短块及初始化口径作出决定。原协议的验收条件是第三种子从头独立完成 300 次实测，再以全部 900 条执行总表、独立复算、完整测试及最终提交。P5 交付提交为 9e66734f。

## P6c 已封存两个种子，第三种子独立排队

20261125 与 20261126 各完成 300 次实测，两份文件指纹、逐题执行顺序、全部 HTTP 尝试和路由动作均已核验。第二种子的封存 SHA-256 为 `6a6585beb27f9973cf0ecc0523ce0fe6a4e6d2189df0dd639d2f6cb86ee429ec`。在这 100 道题上，第二种子的三种策略 Always-Skip、Always-Call、Balanced-Pareto 分别产生 0、174、101 个 API 请求尝试。学习型路由选择 59 道题调用工具，动作符合预先冻结的 100/100 个预测。

20261127 首次测量完成 204 条后退出，队列记录子进程返回码 −9。对应逐题文件摘要为 `ca8047520dcc39ef3886f71cfccb87a940791a3e032ab1b3f0190f99611b00fa`。这批共写入 194 个 API 尝试，其中 192 份带用量，447,872 输入和 185,805 输出 token，归入额外开销。上一作业 `20261210T210605Z-91-fa437927` 已结束，两个完整种子保留原封存。

仅第三种子单独提交至主机 pengxingchen-91 的队列，作业 `20261210T234722Z-91-f0d3ad49` 在空闲的 GPU 1 上按同一冻结顺序从头执行。分支 research/ag-agent-paper-20261207，启动提交 f5ba6f85，进程 1313864。独立入口 `last_seed_runner/launch.py` 启动前核对两个已完成种子的封存。CPU 交付会话 `p6-last-delivery` 在该作业成功后执行汇总、完整测试及交接，状态见运行目录下的 `last_queue_delivery.log` 和 `handoff.json`。

## P6c 首种子已验收，其余两种子进入本机 GPU 队列

20261126 在 GPU 2 上的第一次运行完成 102 条后收到 SIGKILL，进程 1291454 已退出，容器 OOM 计数为 0。该尝试的 93 次请求中有 92 份用量，合计 220,201 输入和 80,690 输出 token。逐题文件摘要为 `983467cd0f04450714c47550c5890f4e7ef9518ce1b9be59e1f657424baaec44`。20261125 的 300 条正式记录已验收。

剩余两种子交由主机 pengxingchen-91 的作业队列在一次单卡分配中顺序执行。作业 `20261210T210605Z-91-fa437927` 实际分配 GPU 1，同型号 RTX 3090。启动提交 42a368f4，首进程 1294248。运行目录下的 `queued_runner/launch.py` 核对已封存首种子、协议、推理程序及队列分配的设备；`allocation_20261210T210605Z-91-fa437927.json` 记录分配凭证。每个种子都从固定序列首题运行至末题，同一种子的三个策略共用一张卡。交付报告按种子列出 GPU、初始化时间和逐策略时延。进度可用 `gpuq jobs`、`live/<seed>/queue_20261210T210605Z-91-fa437927/` 和逐种子退出记录核对。三种子全部封存后发布总表、全量测试和交接。

## P6c 改在 GPU 2 上执行完整三种子实测

首种子 20261125 已封存。冻结的 100 道题各执行三种策略，共 300 条，逐题顺序、文件指纹及 291 次 API 请求尝试的回执均已核对。Always-Skip、Always-Call、Balanced-Pareto 的请求尝试数依次为 0、181、110。Balanced-Pareto 调工具 59 题，实际动作与冻结路由一致 100/100。种子封存文件 `live/20261125/card2_20261210T183157Z/seal.json` 的 SHA-256 为 `3b73ba3165864f91a0b82f133fc7b230cdd6e90976915f523d97d4bc845e41b2`。第二个种子 20261126 已在同一张卡启动，进程 1291454。正式三种子总表待全部封存。

2026-12-11，pengxingchen-91 的 GPU 1 上两次运行均收到 SIGKILL，分别完成 236、199 条，均未封存。第二次终止前最后一次 RSS 为 2,318,840 KiB，进程交换量 0，容器 OOM 计数 0。未取得宿主机内核记录，具体终止来源未知。第二次逐题文件 SHA-256 为 `ea31cdae1d5b8205d83300c7d8bce1f91c1430146344fda7813e5793154fcf32`，206 次请求尝试、202 份带用量回执，469,156 输入及 236,826 输出 token。报告按尝试分别列出两笔额外开销。

已于 GPU 2 空闲时从头启动，GPU UUID 为 `GPU-ea3e2ac8-9b2f-b745-e664-97383baeb898`，与 GPU 1 同为 RTX 3090。工作树 `research/ag-agent-paper-20261207`，启动时基线 5c64934d 并使用新增的 `--gpu-index 2` 选择参数。5 项专项测试通过。此次仍逐个种子常驻加载权重，顺序与单题计时沿用原协议。运行目录下的 `card2_live.sh` 串行驱动三种子、独立复算、全量测试和交付。tmux `p6-live-card2`，控制进程 1281413，首种子进程 1281415，各种子尝试名 `card2_20261210T183157Z`。两次未封存目录均独立留存。续接时检查运行目录的 `card2_live.log`、`card2_process_kib.log`、各种子 `seal.json` 及最终 `handoff.json`。

## P6c 首种子重新实测

2026-12-11，主机 pengxingchen-91。首种子 20261125 的初次进程 1265748 在写完 236 条测量后被终止，shell 记录为 `Killed`，未生成种子封存文件。未获得内核终止原因。该尝试与逐请求回执保存在 P6 运行目录的 `live/20261125/first/`，发生的 API 额外开销单列。正式统计只接收完整种子，初次尝试的 236 条记录不参与策略比较。

中断尝试的逐题文件 SHA-256 为 `ae0ce96549e79f51d9d0f090a0012d9a4ddce574fa8b185ef99f79c9ebd523ec`。已落盘 228 次 API 请求尝试，224 份带用量回执，合计 525,705 输入及 195,431 输出 token。

按同一协议从头执行 20261125，恢复入口为 `artifacts/runs/p6_20261210T142009Z_pengxingchen-91/recovery_live.sh`，工作树分支 research/ag-agent-paper-20261207，恢复启动提交 7d658fd1。已确认 GPU 1 空闲。tmux 会话 `p6-live-recovery`、控制进程 1274157、首种子进程 1274159，逐次重算写入 `live/20261125/recovery_20261210T1706Z/`，运行目录的 `recovery_process_kib.log` 每 20 秒记录 RSS、进程内存峰值与交换量。随后依次执行 20261126、20261127 和封存、报告导出、全套测试、交接。P5、P6a 和 P6b 的结果均已完成。

## P6b 已封存并计分，P6c 开始无缓存实测

P6b 已完成 4B 三种子物理错框前向、全部 556 dev 题的四条件盲预测和来源配对计分。AG-Agent 原序准确率从清洁条件的 85.55% 降至移除证据 65.41%、左右翻转 33.21%、错框 43.47%。SFT+Overlay 对应为 62.83%、65.41%、62.83%、62.23%。累计证据与各自的配对区间在 P6 NAS 目录 `intervene/metrics.json`。P6c 首种子已在主机 pengxingchen-91 的 p6-interventions-profiling 会话启动；每策略测量 100 题，三种子总计 900 次。最终耗时、独立复算、P6 报告和全套验收待实测完成。P5 已交付并推送于 9e66734f。

## P5 已终评，P6a 已计分，P6b 正在单卡前向

P5 六组视图分数与全部最终盲预测已封存。312 个题对、233 个元数据组、152 组逐分支指标及全部转移通过独立复算。[完整终评](../reports/paper_p5_final/README.md) 中，原序身体题的 R-Marked → Init 为 4B 62.93% → 66.56%，9B 61.32% → 63.89%。平均差值的配对 CI 都包含零；提升主要来自人体题。P6a 同图两题均对率在两种规模均下降。P6b 已启动物理错框读出；P6c 和阶段最终复核仍待完成。主机 pengxingchen-91，源码分支 research/ag-agent-paper-20261207。P5 主评分及 P6 驱动源代码起点、运行目录与协议见下方记录。P5 的盲预测摘要与 P6a 原始分解分别在 P5 NAS 目录 blind/seal.json 和 P6 NAS 目录 frames.json。

## P5 全量工具回执已到齐，双规模几何前向进行中

P5/P6 已获授权。P5 运行目录沿用 `artifacts/runs/p5_final_20261209T153215Z_pengxingchen-91`，源码起点 008770dc，主机 pengxingchen-91。624 条工具回执中有 343 条可用标记图。已生成绑定原图、工具回执、标记图和裁剪框的 items.json。p5-view-score 使用一张 3090，依次跑 4B/9B 各三种子；p5-view-pose 收集冻结的动物足端匹配。p5-final-grade 检查 6 份视图封存与动物证据封存后，运行盲预测和 P5 计分。计分后运行独立复算、生成中文报告、验收各分支，再推进 P6a 参考系诊断、P6b 开发集因果干预及 P6c 真实无缓存系统测量。不得根据 P5 分数选择策略。2 项 P5 针对性测试已通过，阶段验收前仍须跑全套测试。

P6 设计已在 P5 计分前封存于 `artifacts/runs/p6_20261210T142009Z_pengxingchen-91`。P6a 使用全部 312 个已批准的同目标题对，P6b 使用完整 556 dev，P6c 使用预先按哈希抽取的固定 100 题。p5-recount-p6a 会话依赖 p5-final-grade 的实测封存与评分结果；三项 P6 结果均待验收。

P6b 的 dev 干预输入已封存。344/556 道题有真实且不重叠的干扰区域（209 道人体检测候选、135 道其他已观测区域），111 道无不重叠候选、101 道无可用原始观察。20261125 种子的 556 道清洁回放与 P1 Init 完全一致，移除证据回放与原图 SFT-Cyclic 完全一致。P5 首种子物理视图已封存。p6-interventions-profiling 会话在 P6a 完成后串行执行三种子错框前向、干预计分与 100 题 × 3 策略 × 3 种子的真实资源测量。p5-publish 会话在独立复算后发布 P5 中文表。检查会话及真实 seal 确认状态。

P6c 实测前的 CPU 等价性核对已完成（`live_router_preflight.json`）。以同一在线函数逐题计算 300 份回报估计与动作，逐一吻合 P3a 封存的批量预测；这些记录不计入端到端实测。已修正 P6b 预测读取 P1 哈希清单时的键，使其与封存路径一致。P5 发布器将 1,107 道官方旧测试与 312 道新来源身体题并列，并从逐题结果补算各分支绝对准确率的 95% 来源区间。

4B 三种子均已完成 624 题几何视图前向；9B 开始运行。终评阶段 API 原始回执计量已完成：2,544 次请求尝试，2,500 份带用量响应，5,264,756 token。其中 Strong API Direct 1,405 次尝试，1,392 份带用量响应。汇总在 P5 运行目录的 api_resources.json。P6b 全三种子清洁/移除对照已在 556 dev 逐题核对，344 张干扰图已检查指纹、裁剪和非重叠性，见 P6 运行目录 intervene/controls_audit.json。

## P5 一次性终评已启动，尚未计分

主机 pengxingchen-91，分支 research/ag-agent-paper-20261207，启动开发基线 0e904e79。负责人确认以 233 个元数据来源组对 312 对题计分。依据可追溯元数据未发现与历史样本重合；Gemini Direct 结果用于衡量同模型标签一致性。版本化运行目录为 `artifacts/runs/p5_final_20261209T153215Z_pengxingchen-91`，协议 SHA-256 为 `de2de89c9cb9e55cb54efbfe32a1b9e8928f6799e6d22365fd3b6d59e01c3352`。公开输入与来源组提案在同级 `p5_final_preflight_20261209T150306Z_pengxingchen-91`。原图分支在 GPU 1 运行，tmux 为 p5-final-raw；强直答与动物几何采集分别为 p5-final-api、p5-final-animals。启动时已检查实际原图输出和强直答回执。续接先核对各会话、日志及分支封存；随后完成人体候选、工具获取、几何读出、冻结路由和全分支封存，再开封计分。

## P5 Gemini 单模型标注已达标

在原冻结的 400 张候选照片中，Gemini 3.8 Flash 单独对身体题、画面题均给出明确有效选项的共 312 张，形成 312 个完整题对、624 条单题标签，达到至少 300 对的目标。人体二选 189 对、动物四选四肢 72 对、动物二选 51 对。原有回执提供 255 对，对 87 个技术失败或格式无效的单题重新请求后新增 57 对。其余 88 张保留排除状态。 本轮无需人工审核。主机 pengxingchen-91，分支 research/ag-agent-paper-20261207，起点 f64d4300，运行与指纹见[交付报告](../reports/paper_p5_gemini_only/README.md)。标注及核验已结束。

## P5 Gemini 与 Kimi 模型标注已完成

Gemini 3.8 Flash 与 Kimi K2.5 分别作答 800 个单题。两家对 421 个单题给出相同有效选项，余下 379 个保留在复核队列。历史 24 题试标两家分别答对 19 题。含试标总计 2014 次请求，成功 1579 次，回执共 2508091 token。这批结果使用模型共识口径。Gemini 在这些标签上的得分只能解释为一致性，P5 人工签发与独立终评仍待完成。 [交付报告](../reports/paper_p5_gemini_consensus/README.md)

## P5 Gemini/Kimi 标注运行记录

主机 pengxingchen-91，起点 885614d0，运行目录 `artifacts/runs/p5_gemini_consensus_20261209T051514Z_pengxingchen-91/`，CPU 控制进程 1138286。第二批历史题试标通过，Gemini 和 Kimi 均为 19/24。生产逐项回执位于 production 下，阶段结束后由报告入口复核与导出。续接前核对协议、进程和已封存回执。

## P5 双模型独立标注试标未通过

在 pengxingchen-91、research/ag-agent-paper-20261207、起点 9c9e9435 上，Claude Sonnet 4.6 与 Kimi K2.5 各独立回答 24 道历史题，48 次请求成功。人体身体题与动物四选使用历史 train 官方答案，画面题使用经过人工复核的历史标签。每类 8 题，冻结门槛要求两家在各类均高于随机水平。即使从完整选项文本提取明确字母，Claude 的人体和画面题各仅答对 1 道。试标已结束，P5 批量调用为 0。下一步需在历史数据上验证替代标注者。原始回执及协议路径、两种解析结果见[试标审计](../reports/paper_p5_consensus/pilot.json)。

## P5 候选集和第三方预标注已交付，待独立人工盲标

2026-12-09，主机 `pengxingchen-91`，分支 `research/ag-agent-paper-20261207`，起点 `acd259ff`。采集与出题源码 `3ffdaf92`，来源事件核验 `0f86b9d3`，人工签发后的强 API 入口 `35e355b8`，网关未返回记录与复算 `b456ee0e`。交接提交可用 `git log -1 -- reports/paper_p5_collection/manifest.json` 定位。运行目录为 `/root/nas/spatialframe_tasks/ag-agent-paper-v1/artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91`。[本批报告与两份盲标包](../reports/paper_p5_collection/README.md) · [文件与协议指纹](../reports/paper_p5_collection/audit.json)

已冻结 400 张候选照片和 400 道英文身体参考系原题，人体二选 220、动物四选 120、动物二选 60。另有 400 道同目标画面题。与 5,853 个历史图像指纹的原图、镜像核验命中 0 张。当前 304 个暂定来源组仍待逐事件人工核实。第三方 GPT-4.1 完成出题和预标注，800 个单题中有 796 份结构化结果，其中两份明确返回 unknown。另外 4 道身体题的 HTTP 404 已按真实回执保留为缺失。含冒烟和重试共 1,427 次视觉 API 尝试，成功 1,396 次，回报 1,404,488 token。采集和审核准备使用 CPU。机器预标注、署名和两份盲标包均保存在 NAS，图片与私有返回未进入 Git。[逐阶段统计](../reports/paper_p5_collection/metrics.json) · [独立复算](../reports/paper_p5_collection/independent_recount.json)

出题控制进程 PID 1115274、1119507 后由 1120465 接续，最后的预标注进程 PID 1121975。已确认本任务的控制、API、离线表单检查和统计进程均已结束。两份实物 ZIP 已离线打开并验证首图，测试未填写真实标注。本次 13 项专项测试、551 项完整 unittest 均通过。题目封存回执 SHA-256 前缀 `f1078b51ad279989`，预标注回执 `75e8a9bb985fb263`，两份包分别为 `3e544a3ce4e63532` 和 `bf3a50ac5dc97f07`。完整哈希见审计。

当前真实人工提交 0 份，签发题 0 道，终评预测 0 条。下一步由两位标注员独立交回 A、B 表单，保管人核实来源、裁决分歧，并按 20 组各抽 1 张、发现错误扩审整组。签发至少 300 个完整题对后，按已冻结的 4B/9B、路由和强 API 协议盲跑，所有预测封存后一次开封评分。P6 待后续授权。[保管人采集与签发清单](final_collection.md)

## P4 9B 规模复现已交付

主机 pengxingchen-91，分支 research/ag-agent-paper-20261207，起点 a688999d，正式 SFT 源码 e98d4cf5。NAS 运行目录 `/root/nas/spatialframe_tasks/ag-agent-paper-v1/artifacts/runs/p4_9b_20261208T092153Z_pengxingchen-91`，smoke_gate.json、各种子适配器、逐步日志、三视图物理前向及盲预测均已封存。正式训练每种子 281 步，合计 3.054 GPU 小时。9B 显式几何相对清零几何的原序增益为 dev +20.44 pp、test +15.21 pp。两划分的全分支、来源配对区间和独立复算已完成，单测 538 项通过、0 失败、0 跳过。单卡 tmux 和本任务 GPU 进程均已退出。已完成本轮全部授权工作，等待确认。[P4 报告](../reports/paper_p4_scale_9b/README.md) · [协议与指纹](../reports/paper_p4_scale_9b/audit.json) · [独立复算](../reports/paper_p4_scale_9b/independent_recount.json)

P4 正式训练 tmux 为 spatial-p4-9b，pane PID 1051091，三种子训练 PID 依次为 1051096、1055663、1061054。训练、前向、独立复算和测试均已结束。评分导出源码 dde43348；交接提交可通过 git log -1 -- reports/paper_p4_scale_9b/manifest.json 定位。

## P3a 二动作路由已完成

主机 pengxingchen-91，分支 research/ag-agent-paper-20261207，起点 c9b8f89e，CPU 运行目录 `/root/nas/spatialframe_tasks/ag-agent-paper-v1/artifacts/runs/p3a_route_20261208T065208Z_pengxingchen-91`。三份 SFT、回答器及几何头冻结。训练来源五折预选 λ=0.090（Balanced-Pareto）与 0.010（High-Accuracy），再封存 dev/test 动作并评分。历史 test 上两点调用率/准确率依次为 60.67%/83.26%、73.56%/84.79%，Init 为 80.37%/85.03%。两个点均优于等预算随机参考，未建立对熵阈值的严格支配。P2 No-Go 后跳过 P3b，本轮交付后等待下一阶段指示。[报告与复算命令](../reports/paper_p3a_routing/README.md) · [独立核验](../reports/paper_p3a_routing/independent_recount.json)

## P2 五折训练门禁已交付

主机 pengxingchen-91，分支 research/ag-agent-paper-20261207。起点 9e1606d0，P1 修复 13d3b345，P2 方法与评分冻结提交 13c62170。在 2,247 道冻结训练题、2,246 个来源组上，三份 SFT 各完成所有循环前向，6,741 条种子逐题记录已独立核验。五折折外相对 Init 的平均净纠错为 -3.67 题，called_fallback 或 animal4 并集为 -3.33 题，判定 **No-Go**。独立复算和 530 项单测通过。本轮交付后等待下一步确认。[P2 实验报告](../reports/paper_p2_dual_stream/README.md) · [门禁数值](../reports/paper_p2_dual_stream/metrics.json) · [运行位置与权重指纹](../reports/paper_p2_dual_stream/audit.json)

## P1 开发集安全回退复算

复用封存的本地前向，三种子各 556 题，原序分别答对 357、367、367 题。外部格式口径与工具失败来源见 [P1 报告](../reports/paper_p1_baselines/README.md)。

## AG-Agent 论文实验 P0、P1 已完成

工作树 `ag-agent-paper-v1`，主机 `pengxingchen-91`，分支 `research/ag-agent-paper-20261207`。起点 `50753737`，P0 资产核验提交 `5ceff525`，P1 准确率核验提交 `422a0b96`。P1 的封存预测、成本回执和 GPU 计时记录保存在 `artifacts/runs/p1_direct_20261207T142232Z_pengxingchen-91/`。本轮完成 P1a、P1b、P1c，后续计划从 P2 的五折训练集净纠错验证开始。

历史官方集 1,107 题上，三个种子的平均原序准确率为 SFT 单序 69.47%、标记视图且清零几何 68.14%、增强 Agent 85.03%、Gemini 直答 70.46%。增强 Agent 比清零几何高 16.89 个百分点，按来源配对的 95% 区间为 [+14.53, +19.36]。556 道开发题上，混合与纯本地分别为 85.55%、63.85%。每道题的工具采集与 GPU 读出分段实测时间相加，三个种子的平均值为混合 29.57 秒、纯本地 4.71 秒。三份延迟封存各覆盖 556 题。63,204 行逐题结果和来源配对区间已独立复算，527 项测试通过。[实验报告](../reports/paper_p1_baselines/README.md) · [逐题结果](../reports/paper_p1_baselines/questions.tsv) · [独立核验](../reports/paper_p1_baselines/independent_recount.json) · [延迟明细](../reports/paper_p1_baselines/dev_pipeline_latency.json)

## AG-Agent 论文实验 P0 已验收

新工作树 ag-agent-paper-v1 基于 50753737，分支 research/ag-agent-paper-20261207，运行主机 pengxingchen-91。CPU 全测 522 项通过，71 项资产哈希通过。9B 第四分片已按固定版本续传，四分片与上游 SHA-256 一致。原始来源组交集 13/24/4，实际冻结清单三组比较的 ID、图像哈希、来源组交集均为空。API 最小调用与计费接口可达。运行地址与独立证据见 [P0 核验](../reports/paper_p0_readiness/P0_readiness.json)。P1 全分母评分结果见上节。

## 2026-12-07 两步 GRPO 已完成

三对 GRPO／同输入监督已从各自相同起点完成训练，六份权重和七份评测模型身份已核验。556 道开发题和 1107 道历史官方题已完整封存并评分。官方原图 SFT、原增强 Agent、完整 GRPO、同输入监督的三种子平均准确率依次为 69.47%、85.03%、78.59%、81.60%。GRPO 比原 Agent 每个种子少答对 79、66、69 题。固定最终回答器，切换调用策略的净收益为 +1、0、0 题；保持原路由，只换回答器则分别净损失 80、66、69 题。保留已冻结的增强 Agent，本轮训练与调参结束。[中文交付、逐题结果和资源清单](../reports/interactive_grpo_v2/README.md)

运行主机为 `pengxingchen-91`，任务分支为 `research/native-joint-evidence-20261125`，训练源码快照为 `2c8fc46d`。三种子共 53,928 个工具决策已独立重放，4,989 条逐题记录及来源配对区间已从封存文件复算。评分后报告因缺少 matplotlib 中断，保留原日志，使用环境已有的 Pillow 单独生成图表，测试和报告已完成。8 项专项测试、522 项完整 unittest 通过。训练和评测进程、交付 tmux 均已退出。完整结果位于[本次 NAS 运行目录](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/)，后续顺序见[实施计划](implementation_plan.md)。

## 2026-12-05 至 06 日训练过程

北京时间 12 月 6 日 06:09，第一对正式训练完成，控制器已启动第二个种子的 GRPO。首对两臂分别训练 6.36 和 5.69 GPU 小时，最终权重已逐文件核对。562 批中的 2247 道题、采样路径、视图和 1124 次更新的学习率逐项匹配。首个 GRPO 种子的 17,976 个调用动作全部由独立随机数流重放一致，811 道训练题给调用决策产生非零优势和。是否带来净纠错，仍待全量评测。[首对训练核验](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/sampling_replay/first_matched_pair.json) · [首种子采样重放](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/sampling_replay/first_formal.json)

北京时间 21:04，首个正式 GRPO 种子已完成 261/562 批，控制器及训练子进程均在服务器 tmux 中运行。对已结束的 32 题冒烟，使用原处理器和实际路径复算出 GRPO／匹配监督分别完成 282／188 次模型前向、64,878／43,252 个输入 token。原打分入口的 80 个视图与复算长度逐项吻合。模型在 256 条采样轨迹中请求工具 138 次，有标记时读缓存，缺标记时使用原图。正式正确率和路由净纠错待三对权重冻结后统一评测。[成本明细](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/cost/smoke.json)

**采样核验。** 用单独初始化的 CPU 随机数流重放正式第一种子的前 7 批，224/224 条调用决策完全一致，断点随机数状态也一致。由选中项的旧概率可以唯一还原的 183 条终答均一致，其余 41 条未计入独立重放覆盖。完整轨迹照常计入准确率。全量评测前将对各正式种子执行同一核验。[前缀回执](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/formal_sampling_prefix.json) · [冒烟回执](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/sampling_replay/smoke.json) · [7 项专项测试](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/sampling_tests.log)

**18:06（北京时间）正式训练更新。** 已核验 2247 道训练原题共 6375 个参考分布。第一条正式链（种子 `20261205`）从冻结起点重启，第一批 4 题、32 条轨迹、两次非零梯度更新和可恢复断点均已落盘。后续两种子、匹配监督及 1107 题终评按控制器顺序执行。新增的终评集成测试通过实际路由、回答器交换与计分入口分别核对两类纠错；当前 6 项专项测试通过。此时没有新方法准确率。[参考索引](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/reference_index.json) · [正式日志](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/20261205_grpo.log) · [终评专项测试](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/endpoint_tests.log)

从已保存的冒烟样本复算，256 条轨迹有 15 条获得辅助奖励。相对在同一组样本上仅用答对奖励，0.1 分加成改变了 32 题中 1 题的请求梯度大小，未反转请求梯度方向。这是固定轨迹的离线对照。正式训练结束后以相同方式汇总全量。[梯度复算与逐题表](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/credit/smoke/summary.json)

**17:30（北京时间）更新。** 32 题技术验收通过，GRPO 和匹配监督各完成 16 次更新并独立核对保存权重。256 条轨迹中，30 个题组探索了两种请求动作，29 组出现答对与答错，26 组给请求决策产生非零优势和。各批首次更新旧概率比均为 1，第二次更新最大偏离 0.248。tmux 控制器 PID 777435 已启动全量训练参考分数计算，正式三种子成绩待产出。按冒烟实测线性外推，三对正式训练循环合计约 39 GPU 小时，另有预计算、加载和评价。源码提交 `2c8fc46d`。[冒烟复核](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/smoke_verified.json) · [运行代码指纹](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/source_freeze.json) · [资源索引](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/resource_index.json)

主机 `pengxingchen-91`，分支 `research/native-joint-evidence-20261125`，设计提交 `2d87b986`。三份增强 Agent 均已在 2247 道训练题和 556 道开发公开输入上回放并核对旧决策，尚未读取本轮官方成绩。训练奖励在启动前固定为答对 1 分，选中冻结两路中唯一能答对的一路且终答正确时再加 0.1。训练和监督控制共用一张 RTX 3090（UUID `GPU-d1dfbcd1-99f5-e9ba-f62f-b2b50e596c95`）。32 题真实 GRPO 冒烟已产生优化更新，在第三批安全断点后中断并恢复，下一批已成功落盘。4 项专项单测通过。三对正式训练和全量评测由 tmux 会话 `spatial-grpo-v2` 顺序调度。续接时先核验实际进程、日志和 done 文件；如会话仍活跃，沿用它。[运行目录](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/) · [协议](../artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91/protocol.json) · [实施方案](interactive_grpo_v2_plan.md)

## 2026-12-05 交互 GRPO 新方案已登记

本轮完成实验设计。已从 11 月官方逐题记录复算 RL 自主与直答均为 770/1107，调用纠错 2 题、致错 2 题；已校验配平 Agent SFT 权重散列和 2247 条训练输入，其中 1881 条有标准标记观察。新方案从三份现有增强 Agent 的实际动作和答案起步，匹配监督与 GRPO 都学习两步决策。验收同时比较原题正确率和固定回答器后的路由净纠错。下一项是仅在训练／开发公开输入核对起点，再用训练集 32 题验证采样及更新。本轮未启动训练、推理或 API 标注。任务分支 `research/native-joint-evidence-20261125`，设计基点 `1d367c27`，主机 `pengxingchen-91`。[完整方案](interactive_grpo_v2_plan.md)

## 2026-12-05 调用策略、标记读出与语言回退

[本轮报告及逐题证据](../reports/native_tool_readout_v1/README.md)。2247 训练题、三种子、556 开发题、1107 官方题。跨种子共享收益的请求策略未在开发集改变任何动作，按计划停在开发阶段。另一个工具读出策略全量官方回放未改变原调用 RL 答案。沿用原路由的语言回退 85.40%，同时启用调用前 RL 和语言回退 85.37%，单独调用前 RL 85.06%，原 Agent 85.03%。组合相对单独调用 RL 平均 +0.30 个百分点，调用决策未获得额外提分证据。读取和组合均已按 4989 条种子题记录核对，最终 514 项完整单测通过。主机 pengxingchen-91，分支 `research/native-joint-evidence-20261125`，起点 `02224e67`。运行目录为 `artifacts/runs/request_readout_20261205T083204Z_pengxingchen-91/` 和 `artifacts/runs/pooled_request_20261205T083634Z_pengxingchen-91/`，本轮计算已结束。

## 2026-12-05 调用策略多轮对照完成

[完整报告](../reports/native_request_epochs_v1/README.md)。2247 题、2246 来源组，训练集上固定两个动作最多可纠正原 Agent 52/49/44 题。冻结原 Agent 与两种回答方式，仅追加训练请求策略。1/4 轮开发正确数持平，16/48 轮均下降。开发选择 1 轮后，1107 题上 RL 正确 934/944/947，与旧局部 RL 相同，原 Agent 934/943/947。当前保留旧局部 RL。分支 `research/native-joint-evidence-20261125`，源码基点 `b9139479`，主机 pengxingchen-91。CPU 训练与评测已结束，三种子全部逐题独立复算；512 项完整单测通过。运行与检查点位于 `artifacts/runs/request_epochs_20261205T021108Z_pengxingchen-91/`。

## 2026-12-05 调用前 RL 官方全量测试已完成

[结果与逐题入口](../reports/native_request_official_v1/README.md)。在 1107 道官方原题上复用已训练策略和真实工具观察。RL 和原 Agent 的平均正确率为 85.06% 和 85.03%，逐种子净正确差 0、+1、0。共 52 道不同题目发生请求变化，两种子纠正同一道人物题，一种子致错一道动物题；每种子平均多请求 16 次。三个种子的 3321 条记录已封存并独立复算，512 项单测通过。分支 `research/native-joint-evidence-20261125`，源基点 `e071b3c7`，主机 `pengxingchen-91`，NAS 工件 `artifacts/runs/request_official_20261205T013243Z_pengxingchen-91/`。本轮评测已退出。

## 2026-12-03 调用前 RL 开发实验

从 `f93ba5c2` 续接，分支 `research/native-joint-evidence-20261125`，主机 `pengxingchen-91`。在 2247 道已有训练题上学习是否请求工具，三种子各评价相同 556 道历史开发题。线性 RL 逐题复现原 Agent 调用。局部 RL 分别改变 20、23、1 次调用，净正确差 +1、+1、−1；两次纠错是同一道题。相对同输入动作监督净差 0、0、−1。冻结的第一阶段模型仍为主版本。本轮结果单列为开发证据；尚无新来源或在线部署的准确率证据。[方法、逐题记录与重放入口](../reports/native_request_rl_v1/README.md)

## 2026-12-03 第一阶段证据已交付

[统一证据入口](../reports/native_fallback_language_v1/evidence.md)含四组主表、两条路径占比、人物／动物分项、纠错与致错、流程图和八个正反案例。对 1107 道原题、1099 个来源组、三个种子的 3321 条预测复算，整数和配对区间与冻结记录一致。RL 相对增强 Agent 平均 +0.36 个百分点（每种子 +13 / −3 / +2 题），相对同输入监督 +0.48 个百分点。主要提升来自增强 Agent。第一阶段材料到此完成，下一项为独立评价来源的库存、许可和成本核查。

分支 `research/native-joint-evidence-20261125`，证据基点 `f2055248`，主机 `pengxingchen-91`。本次只使用 CPU 与已冻结的 NAS 预测和图像。可重建的逐题表、离线页面及校验记录位于 `artifacts/runs/phase1_evidence_20261203T022657Z_pengxingchen-91/`。71 项冻结资产通过校验，桌面与手机宽度的页面检查及完整 510 项单测通过。方法标签仍指向原冻结提交。

## 2026-12-03 第一阶段方法已冻结

本地 Git 标签 `native-fallback-language-v1` 固定[方法与正式结果](../reports/native_fallback_language_v1/README.md)及 [71 项资产指纹](../reports/native_fallback_language_v1/assets.sha256)。本次仅做版本冻结和资产复核。历史官方测试上三阶段均值依次为 69.47%、85.03%、85.40%；RL 较同输入监督平均高 0.48 个百分点。当前主任务转为冻结版本的证据整理与独立来源可行性评估；顺序见[实施计划](implementation_plan.md)。完整资产位于 NAS，本地冻结不代表 GitHub 已同步。

## 固定回退路径语言 RL 官方复测完成

三份 SFT 种子均完成匹配训练、终评和独立复算。1107 道官方原题上，原图 SFT、增强 Agent、完整 RL 系统分别为 69.47%、85.03%、85.40%，同输入监督 84.91%。RL 对 Agent 净增 +13/−3/+2，对 CE 为 +8/+5/+3。平均有增益，严格逐种子稳定标准未达到。后台计算已退出。方法、开发选择历史、分项及 NAS 位置见[完整报告](../reports/native_fallback_language_v1/README.md)。

## 语言 LoRA 人物误改与选项顺序诊断

已完整重现 363 道人物开发题的原顺序输出，冻结 Agent，仅交换语言回答模型的选项顺序。RL 原序/交换/两序语义对齐平均分别 305/299/304；CE 为 314/312/308。RL 的人物标记题纠错 2 次、致错 23 次，原图纠错 3 次、致错 2 次。全 556 题若仅在原图路径采用回答更新，事后回放为 Agent 477、RL 478、CE 477；标记路径保持原 Agent。单种子、开发后提出的结果，尚无独立验证。NAS artifacts/runs/native_language_bias_20261129T123046Z_pengxingchen-91/；无需第三方请求，510 项测试通过。

## 语言 LoRA 正式开发对照已完成

第一份 SFT 种子 20261125；2247 道原训练题、RL 和 CE 相同题序，各完成 281 次更新；冻结 Agent、工具、输入及视觉编码器。二组最终权重均已重载，556 道历史开发题盲预测与归档基线逐题核验。Agent 477/556，RL 458/556（纠正 12，致错 31），CE 468/556（纠正 11，致错 20）。人物 Agent/RL/CE 为 325/305/314（363 题），动物为 152/153/154（193 题）。RL 对 Agent −3.42 个百分点，来源配对区间 [−5.76, −1.08]；对 CE −1.80 个百分点，区间 [−3.24, −0.36]。单种子开发结果不支持推进该设置至官方测试。完整训练、盲预测、权重、metrics.json 和独立 recount.json 在 artifacts/runs/native_language_pair_20261129T104730Z_pengxingchen-91/。代码 03874cf7，验收 52c908f8，510 项 unittest 通过。

## 冻结 Agent 的语言 LoRA 功能验证

第一份 SFT 种子，四道按输入类型选取的训练原题，覆盖两/四选项与原图/标记图。冻结 Agent 分数上叠加同视图语言模型相对其冻结起点的选项分数变化。RL 和同输入 CE 各做一次真实更新；112 个可训练语言 LoRA 张量，逐张量共同初始化，参数探针变化约 1e−5，梯度范数 2.383/5.018。默认 PEFT 副本及重载未能复现精度，失败保留；以冻结实时 SFT 张量初始化、按 safetensors 中的 FP32 权重恢复后两组逐项复现更新后输出。510 项测试通过，GPU 已释放。NAS artifacts/runs/native_language_update_20261129T104441Z_pengxingchen-91/。尚无开发或官方准确率。

## 仅对有奖励分歧的训练题更新路径策略

使用既有 2247 题、四条路径和相同监督起点；三个种子实际用于追加 RL／CE 的题数为 614/614/607，全部训练来源五折留出复核。556 题开发集相对起点 +1/−2/+4，按预定正均值条件进入历史官方原题。1107 题逐种子 RL 为 939/941/952、Agent 934/943/947、起点 939/941/953、匹配 CE 936/941/955。RL 对起点 −0.03 个百分点，对 CE 为 0，原稳定目标未达。对三份封存哈希与整数得分另行复算一致。510 项测试通过；工件为 artifacts/runs/native_mixed_reward_20261129T103626Z_pengxingchen-91/。

## 无标记原因与局部修复

2247 道训练原题有 366 道无标记：几何无效 140、视觉审核不通过 123、渲染回退 76、其余 27。140 例校验失败中，首个定位问题为目标越界 87、主体越界 33、仅辅助元素越界 11、其他结构 9。在 4 个结果目录找到 57 道旧成功候选，全部来自不同工具模型。保持目标框和主体框，11 例仅辅助元素越界中 9 例可重渲染，Gemini 独立请求审查通过 4、拒绝 5。4 例在旧三种子中仅有一次 Agent 错答（1/0/0）；未做模型推理或改写冻结数据，未验证提分。记录位于 artifacts/runs/native_missing_marks_20261129T103247Z_pengxingchen-91/ 的 rows.json、visual_review_summary.json、visual_review/items；510 项测试通过。

## 原题错误来源核对

在 2247 道训练原题中，三种子增强 Agent 错 254/270/238 题。无标记为 111/119/105；仅标记视图正确为 24/29/27（实际路由可用 18/18/19）；原图与标记视图都正确为 31/23/23。若在全部实际可用题上无条件采纳两种视图一致答案，会分别救回 31/23/23 题，同时致错 267/272/250 题。错题工具框和机器审核目标框互不相交 32/39/34 题，这仅是几何不一致证据。无训练、无官方评分。逐题绑定及 510 项测试记录在 artifacts/runs/native_error_geometry_20261129T102739Z_pengxingchen-91/。

## 正确选项概率复算与困难题加权

逐题重放上一轮三个回答头。556 题开发集上，RL 对正确选项的平均概率分别增加 1.545、1.572、1.472 个百分点；按热启动原先答错的题统计，分别下降 1.618、0.659、0.939 个百分点。固定更强的原题监督头作为起点，用训练题正确选项初始概率的逆平方根加权，两种目标使用同样权重。开发正确数为起点 480/481/477，RL 478/477/477，加权 CE 362/377/377；不晋级官方复测。全套 510 项测试通过。NAS 为 artifacts/runs/native_reward_audit_20261129T102138Z_pengxingchen-91/。

## 原始选项奖励的回答层对照

使用原有 22 维特征，在热启动路径概率转换成的原题选项分布上分别优化正确性期望与交叉熵。三份热启动在开发集逐题复现，冻结三个种子的回答头后统一评价。556 道开发题上，热启动 478/479/474、回答层 RL 478/479/473、同输入继续监督 480/481/477。RL 相对起点净差 0/0/−1，未触发官方复评；继续监督净差 +2/+2/+3。运行及成本边界、权重、预测、510 项测试记录位于 artifacts/runs/native_option_20261129T101829Z_pengxingchen-91/。

## 视觉投票改答检查

固定现有四条路径、RL 和匹配监督，仅当可用标记图（否则原图）在选项换序中对新答案的投票份额严格更高时接受改答。2247 道训练题留源预测的三个种子相对热启动净变化为 −2、0、−3；556 道开发原题为 0、0、−1。开发题上拦下 9 次真实纠错、1 次误改；保留 0 次纠错、1 次误改。未触发官方复测，保持原有系统。NAS 工件 artifacts/runs/native_visual_veto_20261129T101458Z_pengxingchen-91/。

## 共享 RL 更新的来源留出验证

三个种子的独立训练旧 RL 相对热启动在留源题上分别纠错/致错 6/8、3/4、8/9。新实验保持四条路径与三个 SFT 不变，三个种子的训练特征共享一个 RL 参数更新，监督对照也共享。2247 道训练原题按来源五折留出，新 RL 相对热启动分别为 7/3、7/15、15/11，三个种子合计纠错 29 次、致错 29 次。556 道开发原题的净增为 +3、+2、0。预定条件未满足，本候选没有执行官方测试。工件位于 artifacts/runs/native_shared_20261129T101208Z_pengxingchen-91/；完整 unittest 510 项通过。

## 11 月 29 日官方原题复测

已在 556 道开发题选出路径概率按答案求和的规则；仅此候选进入历史暴露的 1107 道官方题。三种子原图 SFT 为 763/768/776，增强 Agent 为 934/943/947，监督起点为 936/943/950，RL 为 935/943/953，继续监督为 937/943/955。RL 相对起点平均 +0.06 个百分点，相对继续监督 −0.12。原逐种子稳定目标仍未达到。未引入新模型或重新外发图像。选型、封存预测和评分位于 NAS 的 artifacts/runs/native_disagree_20261129T100610Z_pengxingchen-91/，历史测试评测位于 artifacts/runs/native_warm_test_20261128T134824Z_pengxingchen-91/。评分阶段 NAS 拒绝符号链接，改为复制同一封存文件后恢复。

独立复验的盲预测入口已实现。对 556 道历史开发原题，每个种子分别在独立进程中加载归档权重，增强 Agent、监督热启动、RL、继续监督的四列答案逐题一致。核验目录为 `artifacts/runs/frozen_router_reload_20261128T060221Z_pengxingchen-91`。此次检查没有增加独立评价样本。

独立来源库存核查已完成。热启动 RL 对增强 Agent 的三种子平均净差在 23 个开发来源为正、19 个为负，其余 511 个为零。现有官方划分没有已确认可用的新独立评价集；冻结复验口径及样本量敏感性见[实施计划](implementation_plan.md)。

## 保守路径选择的 RL 复验已完成

开发集的 RL 相对原 Agent、相对直接监督起点的逐种子差分别为 [4, 2, 5]、[3, 2, 2]。[结果报告](../reports/native_warm_router_v1/README.md)

局部细节诊断已结束。[正式复算结果](../reports/native_detail_probe_v1/README.md)已归档。

## 正在运行全图加局部的训练来源诊断

服务器 tmux 会话 `spatial-detail-train-probe`，NAS `artifacts/runs/native_detail_20261125T022557Z_pengxingchen-91`。固定全部 2247 道训练原题和三份独立 SFT 权重，按种子顺序用一张空闲卡评分。先保存各选项换序的实际 logits，再计算强 Agent 与细节答案的纠错、致错和五折留源选择结果。

## 人物姿态与动物足端的三条增强完整链已交付

556 道原题来自 553 个有历史暴露的开发来源组。三个种子的基础模型均答对 300 题，原图 SFT 答对 380、378、377 题，增强 Agent 答对 477、479、471 题。前两步都达到预登记的稳定标准。RL 答对 474、474、472 题，相对增强 Agent 分别少 3、少 5、多 1 题，平均 −0.42 个百分点，来源配对 95% 区间为 [−1.20, +0.36]。同输入追加监督答对 473、476、472 题。当前证据支持保留原图 SFT 与增强视觉 Agent 为主方法。[正式报告](../reports/native_joint_evidence_v1/README.md)

逐题复核显示，三个 RL 分别纠正 2、6、4 题，同时带错 5、11、3 题。动物四选题的 87 次唯一足端匹配中，增强 Agent 每个种子均答对 83 题。其余 469 题沿用原 Agent 的答案。三次独立 SFT 权重、六个增强回答头、开发预测和原题分母均已核验，510 项测试通过。成果提交 `1085b266`，主机 `pengxingchen-91` 的正式任务于 2026-11-24 23:26 UTC 结束。[逐题表](../reports/native_joint_evidence_v1/dev_questions.tsv) · [分层计数与成本](../reports/native_joint_evidence_v1/metrics.json) · [下一项建议](implementation_plan.md)

### 旧裁剪回答与增强 Agent 在训练题上的差异

已从封存的三份训练分数和强 Agent 答案逐题复算。2247 道训练原题中有 1881 道保存了真实标记裁剪分数，其余 366 道在本次清点中沿用强 Agent 原答。对可用图取全部选项换序后对齐的平均概率，按原协议选答案。三个种子依次为 20261125、20261126、20261127。

核对训练图像哈希和自动工具的逐题回执后，1845 题同时具备可用主体框和可见目标框，其中人物 1071 题、动物二选 270 题、动物四选 504 题。其余 402 题中，366 题的工具观察不可用，30 题的目标被遮挡，6 题的目标明确不存在。后两类仍有有效的主体观察。训练标签与部署时可取得的工具框分别保存。[冻结输入协议](../reports/native_joint_evidence_v1/protocol.json)

| 对强 Agent 原答的影响（题数） | 种子 25 | 种子 26 | 种子 27 |
|---|---:|---:|---:|
| 全部采用旧裁剪答案时纠正 | 55 | 52 | 50 |
| 全部采用旧裁剪答案时带错 | 494 | 487 | 465 |
| 其中，Agent 原先未请求工具的题上纠正 | 6 | 11 | 8 |
| 其中，Agent 原先未请求工具的题上带错 | 67 | 56 | 57 |

这些是训练来源上两种已记录答案的事后交叉计数。仅靠旧裁剪确实有机会纠正部分题，如何在回答时识别这些题仍待验证。逐题复算使用 `native_chain_analysis.questions` 读取训练分数后返回的逐题 `marked_choice`及各增强种子的 `train_features.json` 中的 `agent`、`request`，两路答案与训练标签对照。分数与父策略均核对冻结哈希，未产生新的模型回答。[训练分数的 NAS 目录与版本](../reports/native_joint_evidence_v1/protocol.json) · [强 Agent 资产](../reports/native_joint_evidence_v1/resources.json)

## 增强人物姿态和动物四足的完整链准备完成

本研究从独立三链源码 `313a5203` 接续，行为规则在 `d05981e3` 登记。674 份训练公共观察均已从原题和几何重验，388 份唯一匹配。固定 64 张先导训练图仅作实样 CPU smoke，沿用历史原图 SFT 的实际 logits；34 题唯一匹配，30 题复现原父策略。两组 22 维回答头各更新 16 次，4096 个采样、3046 次正确奖励逐项重放。开发无答案公共观察已按其封存总 SHA 核验，556 题、553 个来源，一级定位逻辑请求 140 次、二级足端 114 次、二级计重试物理请求 120 次，87 题出现唯一足端。此时开发答题准确率未计算。

主机 pengxingchen-91，正式 NAS 目录 `artifacts/runs/native_joint_evidence_20261124T175017Z_pengxingchen-91`。tmux `spatial-joint-evidence-v1` 的事件进程 4131752 与内核回执一致。2026-11-24 17:53 UTC 附着时来源采集已完成；下游已绑定原独立三链实际 PID 4124928 和启动计数 1049191735。后者产出三份独立 SFT 与冻结双视图分数后，此任务只用 CPU 完成六个头、盲预测、评价、原始结果复算和本分支正常推送。510 项单测通过。[协议、实样检查和依赖](../reports/native_joint_evidence_v1/preparation/)

## 三条独立训练链已完成准备并挂接上游

独立分支 `research/native-chain-replication-20261125` 从 `551dfc8f` 续接。2247 道训练原题、556 道历史开发原题的公开输入、真实工具观察、来源隔离和原序 BASE 回答绑定已核对。独立开发读出原有四个真实原图探针与原实现各选项分数逐值相同。固定 64 题的 CPU 功能检查使用历史训练分数；实际得到 21 份带关节侧别的观察，RL 和匹配监督各 16 次更新，4096 个采样和 3098 个正确奖励逐项重放。506 项 unittest 通过。CPU 结果只用于功能验证。

主机 pengxingchen-91，正式 NAS 运行目录 `artifacts/runs/native_chain_replication_20261124T171331Z_pengxingchen-91`。tmux `spatial-independent-chain-v1`、事件进程 4124928 已通过内核进程句柄绑定上游 4121029 及启动标识。2026-11-24 17:15 UTC 接手时，下游尚未读取新权重或占卡。上游自己的目录为 `/root/nas/spatialframe_tasks/native-sft-seeds-v1/artifacts/runs/native_sft_seeds_20261124T170415Z_pengxingchen-91`。三个 adapter 全部冻结后，控制器按实际权重、配置和来源解除后续计算依赖，完成后独立复算并推送本研究分支。事件有 12 小时上限；上游退出后若 60 秒内无空卡，保存原因并退出。[冻结输入和事件回执](../reports/native_chain_replication_v1/preparation/)

## 显式几何 Agent 和三种子回答策略开发结果已验收

556 道原题、553 个来源组。原顺序原图 SFT 372 题正确，同读出原图 363，显式几何 Agent 443。相对同读出原图净增 80 题，95% 来源组配对区间为 +11.29 至 +17.51 个百分点。人物题贡献主要增量，动物题相对同读出直答少 1 题。三个 RL 回答头分别答对 448、444、449，同输入追加监督为 450、448、447。RL 比父 Agent 平均增加 4 题，区间跨零，比监督平均少 1.33 题。三个种子共用上游。现有结果支持开发来源上的人物工具增益，RL 独立贡献和完整训练链重复性仍待验证。[中文报告及逐题记录](../reports/semantic_gain_v1/README.md)

主机 pengxingchen-91，执行源码 83b06730。控制器最终状态 complete，498 项测试通过，任务 tmux 已退出。开发预测与原始标注、六个回答头及逐步动作奖励完成复算。[NAS 路径、哈希和回执](../reports/semantic_gain_v1/resources.json)

## 显式工具证据和 RL 三种子复验已启动

姿态工具在训练侧提供了可追溯的解剖证据。按预先固定的 RTMW 关节侧别或 DINO 双侧姿态距离规则，750 道原题有可用侧别，2247 道原顺序训练原题中原图 SFT 答对 1734，应用规则后为 1918，纠正 207、致错 23。人物净增 184，动物维持原答。此结果尚不能说明开发收益。正式候选使用相同的循环平均原图和真实标记输入，与纯置信度门控及同调用去除侧别作对照。[预登记与判定标准](implementation_plan.md)

独立分支 research/native-semantic-replication-20261125，方案基点 19bc200e，执行源 83b06730，主机 pengxingchen-91，tmux 会话 spatial-semantic-replication。64 道真实训练题的烟测已完成，RL 与监督各 16 步，共同初始答案全部一致，4096 次采样和奖励可逐项重放。正式六个回答头等待上游训练缓存和已拟合门控，然后按固定方案训练与验收。 NAS 运行目录为 `artifacts/runs/semantic_gain_20261124T160725Z_pengxingchen-91`，状态为 controller.json。

前瞻资源仅作身份清点。现有 NAS 原始整理库留下 1603 个与已登记图像未匹配的候选图组（人物 1134、动物 469）；来源与历史暴露尚未证实，公开问题为中文。可证独立且符合当前英文原题口径的确认题为 0。完整处置、脚本与哈希保存在 NAS 的 `artifacts/audits/prospective_inventory_20261124T155616Z_pengxingchen-91/`。

## 换序原图读出和双阶段工具门控

训练侧首次留源核查已完成。在原顺序的全体 2247 道训练原题中，原图直答 1734，强制工具 1630，折外门控 1733，相对同权重直答纠正 0、致错 1。这是单顺序训练诊断。训练、开发小批共 10 个历史分数已用冻结的原图 SFT 实际重放，最大绝对差 0，argmax 全部一致。主候选还需全选项换序分数。

主机 pengxingchen-91，任务分支 research/visual-agent-rl-v1-20261024，方案 63d33fd3，执行源 9e2261ab，tmux 会话 spatial-gain-gate-v1。NAS 运行目录为 `artifacts/runs/native_gain_gate_20261124T154544Z_pengxingchen-91`。同路径后缀 .status 和 .log 保存阶段与日志，gate 下保存拟合、开发原始预测和分数。556 道历史开发题用于预登记的一次验收，旧官方测试封存。额外调用和标记前向单独计入成本。[实施步骤](implementation_plan.md)

## 统一视觉 Agent 闭环与官方原题复评已交付

[统一实验报告及逐题结果](../reports/unified_closed_loop_v1/README.md)。开发集 556 道，原图 SFT 与配平 Agent 自主分别答对 372、374。官方原顺序 1107 道，原图 SFT 为 763，配平 Agent 为 762，RL 种子 [20261124] 为 [770]，同输入监督为 [766]。同权重直答、工具纠错／致错与来源配对区间见报告。官方测试曾有历史暴露。完整 480 项 unittest 通过；主机 pengxingchen-91，NAS 运行目录 artifacts/runs/unified_loop_20261124T060052Z_pengxingchen-91，权重和协议哈希见 audit.json。预登记闭环结束。

原题准确率的主比较中，RL 比原图 SFT 多答对 7 题（纠正 50、致错 43），提升 0.63 个百分点，按来源组配对的 95% 区间为 −1.08 至 +2.34。RL 比同输入追加监督多答对 4 题，区间为 −1.08 至 +1.72 个百分点。RL 强制原图直答也答对 770 题，自主调用纠正 2 题、致错 2 题。相对原图 SFT，人物多答对 5 题、动物二选一少 1 题、动物四选一多 3 题。单种子复评观察到总体小幅提升，工具调用的原序净收益为零。[逐题回答](../reports/unified_closed_loop_v1/test_questions.tsv)

各选项循环换序均答对的题数为原图 SFT 570、统一 RL 629、匹配监督 576、未配平 Agent 643。统一 RL 自身强制直答为 635。RL 在至少一种顺序下请求工具的 331 题中，330 题随选项顺序改变了调用决策。独立核对四个模型全部 11,080 条路由和响应，合并得到 502 个实际工具任务，427 个返回可用标记，75 个回退原图。两次服务中断的回执保存在本次 NAS 运行目录的 `controller/recovery_*`，恢复后沿用同一模型、端点和逐请求重试记录。[各组成绩及配对区间](../reports/unified_closed_loop_v1/audit.json)

## 统一视觉 Agent 闭环运行中（2026-11-24）

**配对训练与开发集评价已核验，官方终评冻结并启动。** 同起点 RL 与监督均训练 725 道题、182 步；逐步对齐 5800 次路线曝光与 1274 个回答视图前向。556 题原顺序正确数：原图 SFT 372、未配平 Agent 375、配平 Agent 374、RL 373、匹配监督 367。配平策略自主相对其直答纠正 5、致错 4；RL 纠正 1、致错 3。RL 比匹配监督多 6 题，比配平起点少 1 题。按预登记规则使用主种子 20261124。完整开发复算在 run/development_checkpoint.json，训练核验在 initial_pair_training_audit.json；endpoint_freeze.json 已绑定权重、依赖和官方清单。本轮官方 1107 道复评由 spatial-loop-endpoint 计算；独立结果核验及分支发布由 spatial-loop-publish 接续。

**首个正式 RL 种子训练完成。** 从配平 Agent 权重独立初始化，725 道冻结训练难题、182 步、5800 条轨迹。630 道题同时出现两种动作，452 道题同时出现正确与错误奖励；路线与答案各 5800 次抽样已按种子全部精确复现。RL 权重 SHA-256 为 5b3f6e05479700c11a6f404c1d499935141563c7f1ee34e0256d213689184720，NAS 的 formal_rl_completion_check.json 与 real_rl_checkpoint_replay.json 分别记录全量和真实断点的核查。配对追加监督已在同一台服务器接续，逐步读取实际 RL 视图；验证集与官方复评分数仍待完整评价。

**配平 Agent SFT 已完成。** 实际从原图 SFT 独立初始化；231 步、1842 条训练输入及答案顺序逐条复算一致。动作目标为调用 108、直答 486，另 1248 条屏蔽动作损失。耗时 83.6 分钟（正式训练循环），峰值分配显存 8.88 GiB；最终 adapter SHA-256 为 3d291dc0138e964d67b8c251ed8045e391da6d0e674a980668a60e89a6e770e4。NAS 核验为 run 下 balanced_completion_check.json。服务器已接续从该权重计算 725 道难题的策略参考分数，正式 RL 与匹配监督、开发准确率及官方复评仍待后续阶段。

按[配平、交互 RL、匹配监督与终评顺序](implementation_plan.md)推进；已核对轨迹及实际权重，原图 SFT 和上一轮零调用模型保留。配平 SFT 两次真实 smoke 更新通过，正式 231 步训练已开始并有实际梯度。首段训练源码 2d708e33，主机 pengxingchen-91，NAS run 为 artifacts/runs/unified_loop_20261124T060052Z_pengxingchen-91，首段 tmux spatial-unified-loop，训练控制日志在同名 .launch.log。后续控制器由 tmux spatial-loop-endpoint 按首段进程的内核句柄接续，状态写入 run/controller/status.json。开发成绩、RL 与终评分数待各阶段实际完成。运行时使用单张空闲卡，保留旧日志及无关修改。独立逐步权重、真实轨迹和故障回执按 run 路径核对。首次接续尝试发现当前 Conda 没有 Python pidfd_open 包装；已改用系统 libc 同一内核接口，重新绑定首段真实进程，首次失败回执保存在 controller/initial_attach_failure.json。

## 统一 Agent SFT 开发评估完成（2026-11-24）

[训练、逐题评分及强制工具诊断](../reports/unified_native_agent_sft_v1/README.md)。一份 LoRA 混训 1842 条，1 轮 231 步。556 题旧 SFT 372、新权重直答 375、自主 375，自主请求 0；全量强制工具 358，纠错 32、致错 49。判定：回答变化带来小幅开发差异，自主路由退化；下一步优先处理动作监督，不直接启动 RL。正式 run 为 artifacts/runs/unified_sft_20261124T022451Z_pengxingchen-91，训练入口版本 2616aa91、报告版本 22dd0929。权重、断点及复算记录见报告，任务会话已退出；476 项测试通过。

## 统一 Agent 训练轨迹阶段完成

[全量报告与独立复算](../reports/unified_agent_trajectories_v1/full/README.md)。2247 道训练原题已处置，SFT 示范 1842 条，困难题 725 道；学生双路径计数为 {'both_wrong': 405, 'both_right': 1522, 'broken': 212, 'fixed': 108}。Gemini 自主动作与程序指定调用分别记录。完整 NAS 证据位于 artifacts/runs/unified_traj_20261123T053423Z_pengxingchen-91，训练清单与压缩交付按 ID 联结，474 项单测通过。人物与动物四选一／二选一均有工具纠错；108 条调用正例中 8 条为教师自主调用、100 条为程序指定。下一阶段按实施计划训练统一 Agent SFT。本轮止于数据交付。

## 2026-11-23 统一视觉 Agent 已完成规划，待启动训练轨迹阶段

当前接手位置是[实施计划顶部的阶段 1](implementation_plan.md)，科学口径见[统一训练与评价协议](experiment_protocol.md#统一视觉-agent-的训练与评价)。旧系统官方终评已经完成；统一策略尚未构造新轨迹、训练或评测。本次为文档交接，主机 pengxingchen-91，任务分支 research/visual-agent-rl-v1-20261024，规划基点 f7a5bc70；无本轮运行 ID 或计算进程。历史产物及未提交日志仍在原位置。

2026-11-23 配置交接：NAS 项目根目录 .env 已切换 gemini-3.8-flash；网关模型列表与合成双色图 chat 请求均返回 HTTP 200，应答顺序正确。阶段 1 已区分 Gemini 自主示范、工具实际执行、冻结学生双路径评估。当前仅完成配置与协议更新，小批真实训练轨迹尚未启动。新会话按实施计划顶部阶段 1 续接。

下一次续接先对齐 2247 题的直答、工具观察和回答缓存，交付双路径缺口及第一批端到端真实轨迹，再补齐训练清单。完成标准见阶段 1；共同 checkpoint 和真实证据均可追溯后，下一阶段训练一个同时回答人物与动物的 Agent SFT。下方各节为历次阶段记录。

## 官方 1107 道原题终评完成

[终评报告、配对区间与逐题回答](../reports/native_official_endpoint_v1/README.md)。原顺序原图 SFT 为 763，选择性工具为 762，RL 三个种子为 [843, 841, 843]，匹配监督为 [844, 852, 851]。全部换序与原顺序分别复算，共 472 项测试通过。运行主机 pengxingchen-91，权重、输入、运行目录及原始预测位置见报告与 audit.json。终评后冻结结果，不使用本次终评进行筛选或重训。

## 人物原题 RL 完成（2026-11-22）

[人物姿态 RL 报告与逐题结果](../reports/native_human_pose_rl_v1/README.md)。沿用冻结工具和语言模型，以 1260 道人物训练原题拟合回答策略头。363 道验证题从 255 提高到 285；匹配监督 284。逐题重载核验完成，官方测试封存。源基点 d133d155，主机 pengxingchen-91，CPU 运行及哈希索引见报告。

## 回答 RL 改进实验完成（2026-11-22）

[三种子报告、逐题预测与核验](../reports/native_rl_improvement_v1/README.md)。556 道验证原题：原图 SFT 372，加入工具 382，人物保留原回答器、动物使用 RL 后为 386、385、387；相同分流的追加 SFT 为 387、385、386。新训练六份四选一回答权重，两种训练目标均值相同。六个旧权重及 Init 已完成换序对照，真实权重重放及逐题复算通过，469 项单测通过。运行主机 pengxingchen-91，两个 NAS 运行目录、源码提交、资源索引见报告。本阶段计算结束，下一步冻结动物分流和匹配监督的官方评测方案，1107 道测试尚未使用。

## 原题回答 RL 与匹配追加 SFT 已完成（2026-11-21）

[三种子验证报告及逐题交付](../reports/native_answer_rl_v1/README.md)。相同路由、冻结 SFT 起点 382/556。三个种子 RL 为 383、376、381；追加 SFT 为 389、384、385。全部适配器独立重载，奖励与逐题成绩复算，468 项单测通过。677 次工具请求产生 569 个可用训练观察，全部 2247 题进入各组训练。NAS 运行 ID 为 native_answer_rl_20261121T060227Z_pengxingchen-91，训练与报告代码见 7b5ce2ac，计算、后台监控均已结束。各组权重、预测与轨迹哈希见 audit.json。下一步冻结选择性工具和追加 SFT 作为最终候选，按方案准备最终训练及官方测试。

## 原题工具路由验证已完成（2026-11-21）

[完整报告与逐题交付](../reports/native_tool_val_v1/README.md)。556 题全分母，固定 SFT 原图 D 372，选择性标记 R 382，同路由无标记 RO 374，全调用 F 363。验证选定阈值 0.75，228 次请求，175 次有可用观察。NAS 目录 `artifacts/runs/native_tool_val_20261121T024424Z_pengxingchen-91/`，执行代码提交 8e7abc3c；TLS 中断后同端点直连续跑，保留尝试日志。两阶段已退出；权重、观察、源图及程序哈希见报告索引。原始分数独立复算通过，468 项单测通过。下一阶段冻结路由和回答起点，比对 RL／匹配追加 SFT。

## 原图验证完成（2026-11-21）

[556 题原图验证报告](../reports/native_sft_val_v1/README.md)。基础模型 300/556，SFT 372/556，净增 72 题；逐题独立复算一致，466 项测试通过。两组均完成并退出，源基点 50442b96，NAS 运行身份、权重和逐题分数详见报告与协议。下一阶段在相同验证题上比较选择性工具和 SFT 原图直答。

## 原题 SFT 已在服务器启动（2026-11-20）

固定 v2 全部 2247 道官方训练原题。逐题核对原问题、选项和官方金标通过；启动协议记录输入、监督、图像来源及脚本 SHA256。基础权重和训练配置见实验协议。主机 pengxingchen-91，GPU 0，tmux 会话 `native-sft-v1`，正式进程启动 PID 3817229；源基点 0fe3817b，具体执行源码为运行目录 runner.py。8 题 smoke 已成功保存 adapter；正式训练独立初始化，第 1/281 次更新已观察到非零梯度和 LoRA 参数变化。全套 466 项单测通过。

NAS 运行目录为 `artifacts/runs/native_sft_v1_20261120T145921Z_pengxingchen-91/`。看 `train/steps.jsonl` 获取实时进度，结束时核对 `train/result.json`、2247 题、281 步及 adapter 权重哈希，再开展原图验证集对照。此条为启动交接，最终权重及准确率待核验。

## 内部划分复查：新版训练清单

[858题复查与新版训练清单](../data/annotations/native_final_review_v2/README.md)已发布。858 题中转回 620（旧 final 454、dev 166），238 保留排除。现行已验收训练集 2247 题；验证 556、官方测试 1107 不变。主机 pengxingchen-91，源基点 7d6f693c；未发 API、未训练，无本任务后台进程。下一步以同一清单开展原图基线与 SFT。

## 2026-11-20 原题最终验收完成

[最终复标验收与可训练清单](../data/annotations/native_final_review_v1/README.md)已交付。3880 道闭合，2547 道标注验收通过，1627 道可训练（825 人物、802 动物）。本次最后一轮挽回 226 道可训练原题。主机 pengxingchen-91，后台任务已退出；NAS 运行和哈希在发布 manifest，发布前基点 a8f7f5e2。终验、清单复算与 466 项测试通过。1 个耗尽技术重试的非训练来源、10 个不合规响应未接收。未启动训练。

## 2026-11-20 原题最后一轮复标

[最后一轮复标与验收](../data/annotations/native_official_full_review_v1/README.md)已启动（源基点 7b31ab0c，主机 pengxingchen-91，tmux sf-native-last-review）。1253 条重审、训练合格 466 条优先；之后统一验收既有 1474 条暂定标签与本轮恢复项。当前运行中，尚无最终通过数。完整 unittest 466 项通过。

## 全官方训练集覆盖标注

[全覆盖复标协议](../data/annotations/native_official_full_review_v1/README.md)已冻结 3880 道处置名单（1153 复用、446 处理中、2281 自动接续）；源 3e2c8d63，主机 pengxingchen-91，双 tmux 与接续锁已核验，详见链接。当前为后台运行中，非最终验收。

## 官方训练原题复标 v3

[官方训练池与复标队列](../data/annotations/native_official_v3/README.md)已生成：官方金标训练池 2152 题，新 446 题视觉重标已在 pengxingchen-91 的 sf-native-original-relabel-v3 tmux 启动；不可把准备完成当作复核完成。源基点 4cb006eb，466项测试通过。运行目录及恢复说明见链接。

## 已标注图上的官方原题扩充（v2）

[扩充版原题清单](../data/annotations/native_official_v2/README.md)已完成：1153→1706，人物365→918，动物788不变。556道验证和1107道测试不变；主机 pengxingchen-91，基点 fa7e9d13，完整测试466项通过，无训练或驻留进程。下一步用 v2 做原图基线与 SFT。

## 官方原题清单与评分器已交付

[冻结清单与验收报告](../data/annotations/native_official_v1/README.md)：训练 1153、验证 556、测试 1107。主机 pengxingchen-91，源基点 e65932c0，完整测试 466 项通过；未调用 API 或启动 GPU。下一阶段仅进行原图基线和原题 SFT。

## 2026-11-19：论文主任务与原始划分审查完成

已完成[任务选择与论文实验调研](mirrorqa_native_pipeline_research.md)。主任务采用 MirrorQA 官方原题、原选项及原金标，test 1,107 题：人物二选一 725、动物二选一 104、动物四选一 278。内部 469 道人物原题与派生配对题转为补充评价。旧发布训练库有 487 张与官方 test 图像哈希相同；旧回答 RL 的 204 张训练图有 36 张命中。保留其开发结果，论文实验从未加载项目权重的基座另起。官方三份题表哈希、来源组重叠、旧训练表和测试图片目录已于 `pengxingchen-91` 核对；源提交 `1f3baaeefb68b850840edd63137342a58d695e71`。本阶段只做调研和文档核查，无模型/API 标注、训练或 GPU 任务。下一步：编制原题合规训练清单、排除表与官方一致的评分器，再开始原图基线。

## 实验前最终清点完成（2026-11-18）

5837 张库存已闭合，正式版保留 4500 张、7414 题。新增冻结人物原题清单 1077 道，train/dev/final 分别为 529/79/469；仅配对监督的 1601 张保留原有用途。人物原题工具观察尚待按原题绑定。见[清点报告](../data/annotations/experiment_inventory_v1/README.md)。本轮没有训练或评价。

## 下一轮评价口径（2026-11-18）

已更新[实施计划](implementation_plan.md)。人物原题准确率可独立支持该任务的增益结论，下一步从正式发布来源中核对可评分人物原题。本次未启动训练或评价。

## 全库存数据集正式发布（2026-11-18）

库存 5837 张，最终保留 4500 张、7414 题，排除 1337 张。人物 5828 题、动物 1586 题。终验抽查 246 张、扩查 1234 张。原始回执、全库文件检查、正式清单复算、浏览器检查及完整 unittest 已核验。对应主机 pengxingchen-91，发布器源码提交 ca56ad1a。见[中文交付报告](../data/annotations/pipeline_full_release_v1/report_zh.md)和[核验记录](../data/annotations/pipeline_full_release_v1/verification.json)。全量数据标注阶段结束，等待结果检查。

## 2026-11-18 最后一轮标注和发布清单

209 张有题疑难图完成 API 裁定与盲复核，33 张获得暂定标签，其中 22 张通过编题和已有隔离检查，产生 14 道动物题和 16 道人物题。新增人物工具 run `20261118T062717Z_pengxingchen-91_last_retry_human_tools` 已完成 16/16，13 条有标记，3 条回退原图。完整 unittest 在该 run 的 `release_unittest.log` 中记录 464 项通过。全库发布数量读取完成验收后的 manifest。观察合并器和候选发布器对应 tmux 会话 `sf-last-retry-reconcile` 和 `sf-release-build`，运行日志在同一 run 目录。


## 2026-11-18 全量标签权威合并与共识几何恢复

- 最新标签快照为`overlay_completed_20261118T0600Z`：5837张库存中1893张历史已验收、3707张机器暂定、237张未解决，共5600张具备可用语义标签（95.94%）和8454道可编译问题。237张未解决中206张保留了冻结问题（人物150、动物56），31张人物库存无可可靠生成的问题；旧`unresolved_breakdown.json`曾错误用未编译的`question_ids`判断是否有题，现已按绑定annotation复算并修正。机器暂定标签仍为`accepted=false/evidence_verified=false`，未启动训练。
- 1450道人物题缺少实际工具观察。冻结队列`artifacts/pipeline_full_v1/repair_v2/missing_tools_20261118T0615Z`含880道肢体与570道面部题；独立run=`artifacts/runs/20261117T221500Z_pengxingchen-91_full_missing_human_tools_v2`。肢体候选已完整终态：880/880身份、问题、原图及候选图哈希通过，其中224条严格复用，656道题对应328次新图像计算，GPU已释放。
- API阶段4题真实smoke为4/4成功，助手实际查看肢体及面部渲染无明显错位。全量1450题已在tmux `missing-human-tools-v2-api-full-20261118`启动，PID 3432893，4并发、第三方API、无GPU；从`.env`冻结模型`claude-fable-5`和服务地址，不向API提供监督答案。续接只观察同一run的`api_v1/full_status.json`，终态后做逐项身份/哈希/失败审计、固定抽查和版本化合并，不并发重启。
- tmux `missing-human-tools-v2-post-audit-20261118`（PID 3434231）为只读终态接续器：每30秒读取同一原子状态，只有原API PID正式complete并退出后才运行`audit_human_tool_api_run.py`；失败状态保留现场并退出，绝不自动重跑。冻结视觉抽查计划覆盖725张源图/1450题，共37组，每20张种子抽1张且同图两题共同核查。
- `assemble_full_repair.py`现将“annotation是否保留问题”和“是否编译为训练题”分开记录，避免未解决样本被误报为无题；相关15项回归测试通过。
- 新工具冻结抽查第8组发现题目有效性错误：题干称三人中间白衬衫男孩举蓝伞，原图实际为左侧蓝外套男孩持伞；工具两题均保守不可用并正确回退原图，但标签组必须扩查。已冻结该组20张/40题公共队列，不含答案或几何；独立盲核run=`20261117T230400Z_pengxingchen-91_human_tool_validity_group8_v1`已prepare。tmux `human-tool-validity-group8-after-main-20261118`仅在主1450题完整审计通过后启动4并发盲核，当前零请求，不干扰主任务。

- 最新权威候选快照为`overlay_completed_20261118T0500Z`：5837张中1893历史复用、3639机器暂定、305未解决，合计5532张已有可用标签（94.8%）；8397道可编译问题。alignment audit通过，新增机器标签均`accepted=false/evidence_verified=false`，未启动训练。
- 共识几何v2已终态审计377/377：263恢复、114未解决；定向格式/不确定重试v3已终态审计19/19：14恢复、5未解决。两轮均不向API暴露冻结共识答案，只有新盲标匹配至少两次旧盲审共识且schema有效才暂定。
- 剩余305张包括31张无可冻结问题和274张有问题但长期不确定/冲突。最终机器语义裁定入口`adjudicate_full_semantic_conflicts.py`要求候选可见裁定与候选不可见盲复核答案一致，继续允许不确定。首个4项smoke 0恢复；覆盖5类的10项分层smoke仅1恢复，证实是低收益困难尾部。
- 用户目标为尽可能完成全量，274项最终双检查仍已在tmux `semantic-adjudication-v1-20261118`启动，run=`artifacts/runs/20261117T211000Z_pengxingchen-91_semantic_adjudication_v1`，PID 3427054，4并发、第三方API、无GPU、无训练。续接只观察/恢复同一run；终态后审计并按有序覆盖链合并。
- 新快照`artifacts/pipeline_full_v1/repair_v2/overlay_completed_20261118T0400Z`已合并全部终态标签重试，正式去重口径为5837张库存：1893历史复用、3362暂定、582未解决，共8064道可编译问题；`accepted=false/evidence_verified=false`，没有训练。合并器只允许无题记录继续保持`unresolved`，禁止空来源覆盖生成问题或成为可训练标签，13项相关回归测试通过。
- 796条旧未解决重试已完整退出并核验：473暂定、323未解决。31张无原题库存的独立问题生成也已退出并核验：31项均未解决、0个问题被强行生成。
- 582项未解决拆解：377项已有至少两次有效盲审对语义答案达成一致，100项有有效回答但无多数共识，105项无足够有效回答。377项主要因目标框、锚点或肢体结构字段未通过严格几何一致性而滞留。
- 新入口`scripts/annotation/adjudicate_full_consensus_geometry.py`只对上述377项做一次新的第三方API像素几何盲标，不向API暴露冻结语义共识；只有新答案匹配至少两票共识且完整schema通过才输出暂定标签。4项真实smoke终态为3暂定/1冲突未解决。
- 全量run=`artifacts/runs/20261117T200100Z_pengxingchen-91_consensus_geometry_v2`已在tmux `consensus-geometry-v2-20261118`启动，PID 3422256，4并发、无GPU、无训练；现场状态2/377（1暂定/1未解决）且进程存活。续接时观察同一run，终态后做完成审计并合并新覆盖，不能并发重启。

## 2026-11-17 全量标签去重收口与剩余盲重试

- `assistant_review_retry_v4`已完整退出并审计409/409：360暂定、49未解决；最后1条既有生成题独立重试也已退出并审计，结果仍未解决，未强行补造答案。全部保持`evidence_verified=false`、`accepted=false`，没有训练。
- 新覆盖层`artifacts/pipeline_full_v1/repair_v2/overlay_completed_20261117T1545Z`逐项合并所有已完成标签覆盖，权威去重口径为5837张库存：1893历史复用、2889暂定、1055未解决。此前按各批暂定数直接相加会重复计算，已废止该口径。
- 1055条未解决中，827条仍绑定旧base或首轮repair，未经过新版像素坐标盲重试；其中31条没有原题或既有生成题。其余796条（人物520、动物276）冻结为`full_unresolved_legacy796_retry_queue.jsonl`，与既有覆盖队列ID交集为0，不提供旧答案或提示。
- 796条任务已在tmux `full-unresolved-retry-v5-20261117T1552`启动，run=`artifacts/runs/20261117T155026Z_pengxingchen-91_full_unresolved_legacy_retry_v5`，4并发、第三方API、无GPU、无训练。启动后现场状态3/796且PID 3404847存活；应续接观察同一run，不能重启或并发混跑。
- 31张无题库存已准备独立run `artifacts/runs/20261117T155500Z_pengxingchen-91_blank_question_generation_v1`，入口`generate_full_coordinate_labels.py`先盲生成问题再固定问题进行独立复核；当前仅prepare，必须等待796条任务结束并审计后顺序启动。

## 2026-11-17 动物组51/52/53固定核查

- batch098实际查看右侧羊最后方蹄、豹最后方腿、大象最前腿3原图及2条观察：羊定位相容；豹目标框同时覆盖两条后腿，撤回并回退原图，触发动物组52整组扩查；大象工具不可用、原图回退哈希一致，前腿遮挡使标签有效性待复核。组52当前17条可编译观察、另3成员无可编译题，最终组验收false。累计324记录：243相容、67撤回、12回退、2未运行。

## 2026-11-17 动物组49当前观察扩查闭合

- batch097实际查看两只棕熊抬掌、猫唯一可见眼3原图3观察，3条定位均唯一且相容。动物组49当前13条可编译观察已全部核验：9相容、3撤回、1不可用回退；另7成员无可编译问题，最终组验收仍为false。全局累计321记录：242相容、66撤回、11回退、2未运行。

## 2026-11-17 动物组49扩查第三批

- batch096实际查看牛最后方蹄、黑毛周围猫眼、猫闭眼3原图及2条观察：牛工具不可用、原图回退哈希一致；两条猫眼定位相容。组49累计已查10/13条当前可编译观察；全局累计318记录：239相容、66撤回、11回退、2未运行。

## 2026-11-17 动物组49扩查第二批

- batch095实际查看马最靠后后蹄、雪豹最后方腿、鸡前方爪3原图3观察：马/鸡2条定位相容；雪豹目标框覆盖两条后腿范围，1条撤回并回退原图。组49累计已查7/13条当前可编译观察；全局累计315记录：237相容、66撤回、10回退、2未运行。

## 2026-11-17 动物组49扩查首批

- batch094实际查看大象最后方腿、马最后方腿、长颈鹿唯一可见眼3原图3观察：大象/长颈鹿2条定位相容；马目标框同时覆盖两条后腿，1条撤回并回退原图。组49累计已查4/13条当前可编译观察；全局累计312记录：235相容、65撤回、10回退、2未运行。

## 2026-11-17 动物组48当前观察扩查闭合

- batch093实际查看犬后方腿原图及观察，目标框同时覆盖两条后腿，撤回并回退原图。动物组48当前14条可编译观察已全部核验：11相容、3撤回；另6成员无可编译问题，最终组验收仍为false。全局累计309记录：233相容、64撤回、10回退、2未运行。

## 2026-11-17 动物组48扩查第四批

- batch092实际查看猫后方腿、水牛抬蹄、豹最前腿3原图3观察，3条定位均唯一且相容。组48累计已查13/14条当前可编译观察，只剩1条待查；全局累计308记录：233相容、63撤回、10回退、2未运行。

## 2026-11-17 动物组48扩查第三批

- batch091实际查看牛最后方后蹄、马抬蹄、犬前抬掌3原图3观察，3条定位均唯一且相容。组48累计已查10/14条当前可编译观察；全局累计305记录：230相容、63撤回、10回退、2未运行。

## 2026-11-17 动物组48扩查第二批

- batch090实际查看大象最前腿、犬唯一可见眼、猫前伸腿3原图3观察，3条定位均唯一且相容。组48累计已查7/14条当前可编译观察；全局累计302记录：227相容、63撤回、10回退、2未运行。

## 2026-11-17 动物组48扩查首批

- batch089实际查看羚羊最后方腿、虎抬掌、蜥蜴单眼3原图3观察：虎/蜥蜴2条定位相容；羚羊目标框覆盖后躯及多条后腿范围，1条撤回并回退原图。组48累计已查4/14条当前可编译观察；全局累计299记录：224相容、63撤回、10回退、2未运行。

## 2026-11-17 动物组47/48/49固定核查

- batch088实际查看鸡前方爪、黑猩猩上举肢体、狮子最后方腿3原图3观察：鸡1条定位相容；黑猩猩目标框包含大段躯干、狮子目标框同时覆盖两条后腿及后躯，2条撤回并回退原图，分别触发动物组48/49整组扩查。组48当前有14条可编译观察、6成员无题；组49有13条可编译观察、7成员无题，最终组验收均为false。累计296记录：222相容、62撤回、10回退、2未运行。

## 2026-11-17 动物组44当前观察扩查闭合

- batch087实际查看羚羊身体前方腿原图及观察，目标框同时覆盖两条前腿并包含大段躯干，撤回并回退原图。动物组44当前11条可编译观察已全部核验：9相容、2撤回；另9成员无可编译问题，最终组验收仍为false。全局累计293记录：221相容、60撤回、10回退、2未运行。

## 2026-11-17 动物组44扩查第三批

- batch086实际查看猫闭眼、猫黄色眼、狼较前后掌3原图3观察，3条定位均唯一且相容。组44累计已查10/11条当前可编译观察，只剩1条待查；全局累计292记录：221相容、59撤回、10回退、2未运行。

## 2026-11-17 动物组44扩查第二批

- batch085实际查看猞猁竖直前腿、白色幼畜带标耳、单耳动物3原图3观察，3条定位均相容；单耳图像物种更似水獭而非题目所称海狸，观察保留、标签有效性待复核。组44累计已查7/11条当前可编译观察；全局累计289记录：218相容、59撤回、10回退、2未运行。

## 2026-11-17 动物组44扩查首批

- batch084实际查看犀牛较后前蹄、马最前腿、马抬起前蹄3原图3观察，3条定位均唯一且相容，未复现固定抽样项的双腿框问题。组44累计已查4/11条当前可编译观察；全局累计286记录：215相容、59撤回、10回退、2未运行。

## 2026-11-17 动物组42/44/46固定核查

- batch083实际查看犀牛最后方后蹄、斑马最后方腿、单眼动物3原图3观察：犀牛/单眼2条定位相容；斑马目标框同时覆盖两条后腿，1条撤回并回退原图，触发动物组44整组扩查。组44当前冻结快照有11条可编译观察、另9成员无可编译题，最终组验收仍为false。累计283记录：212相容、59撤回、10回退、2未运行。

## 2026-11-17 动物组40当前观察扩查闭合

- batch082实际查看犬闭眼、马最靠后后蹄、牛带标耳3原图3观察，3条定位均唯一且相容。动物组40当前13条可编译观察已全部核验：9相容、4撤回；另7成员无可编译问题，最终组验收仍为false并待新标签编译后补查。全局累计280记录：210相容、58撤回、10回退、2未运行。

## 2026-11-17 动物组40扩查第三批

- batch081实际查看左侧长臂猿上举肢体、鹿最后方腿、猫闭眼3原图3观察：长臂猿目标框包含大段躯干、鹿目标框同时覆盖两条后腿，2条撤回；猫标记唯一但原图两眼均近似闭合，观察保留、标签有效性待复核。组40累计已查10/13条当前可编译观察；全局累计277记录：207相容、58撤回、10回退、2未运行。

## 2026-11-17 动物组40扩查第二批

- batch080实际查看羚羊前伸腿、棕熊抬掌、马最后方腿3原图3观察：棕熊1条定位相容；羚羊和马目标框均同时覆盖两条腿，2条撤回并回退原图。组40累计已查7/13条当前可编译观察，确认双腿框不是单一样本偶发；全局累计274记录：206相容、56撤回、10回退、2未运行。

## 2026-11-17 动物组40扩查首批

- batch079实际查看犬最后方腿、海豹闭眼、雪豹抬起后掌3原图3观察，3条定位均唯一且相容，未复现固定抽样项的双腿框问题。组40累计已查4/13条当前可编译观察；全局累计271记录：205相容、54撤回、10回退、2未运行。

## 2026-11-17 动物组38/39/40固定核查

- batch078实际查看大象最后方腿、马最后方腿、羚羊最后方腿3原图3观察：大象/马2条定位相容；羚羊目标框同时覆盖两条后腿，1条撤回并回退原图，触发动物组40整组扩查。组40在当前冻结快照有13条可编译观察、另7成员无可编译题；扩查文件已绑定输入哈希，最终组验收仍为false。累计268记录：202相容、54撤回、10回退、2未运行。

## 2026-11-17 动物组34/35/36固定核查

- batch077实际查看狐狸最后方掌、北极熊最前掌、牛带标耳3原图3观察，3条均与问题相容；牛耳以橙框定位耳标、虚线框提供对应耳部范围。累计265记录：200相容、53撤回、10回退、2未运行。

## 2026-11-17 动物组31/32/33固定核查

- batch076实际查看羚羊抬蹄、羊后方足、猫侧伸腿3原图3观察，3条目标定位均唯一且与原问题相容。累计262记录：197相容、53撤回、10回退、2未运行。

## 2026-11-17 动物组26/27/30固定核查

- batch075实际查看大象轻抬足、犬最前腿、羚羊最前腿3原图3观察，3条目标框均唯一覆盖题目所指肢体；羚羊场景中的狒狒未被误选。累计259记录：194相容、53撤回、10回退、2未运行。

## 2026-11-17 动物组21/24/25固定核查

- batch074实际查看猪带标耳、羊最后方后蹄、最右侧大象最前腿3原图3观察：猪/羊2条定位相容；大象目标框同时覆盖两条前腿，不能唯一表示题目所指单腿，1条撤回并回退原图。累计256记录：191相容、53撤回、10回退、2未运行。

## 2026-11-17 动物组16/19/20固定核查

- batch073实际查看猫红眼、棕熊抬掌、牦牛最后方蹄3原图及2条观察：猫/熊定位相容；牦牛工具不可用、原图回退哈希一致，但画面同时有成年牦牛和幼崽，主体可能歧义，标签有效性保持待复核。累计253记录：189相容、52撤回、10回退、2未运行。

## 2026-11-17 动物组15当前观察扩查闭合

- batch072实际查看大象最前腿原图及观察，目标框唯一覆盖最前方前腿，定位相容。动物组15当前17条可编译观察均已核查，另3成员尚无可编译问题，最终组验收仍为false并待新标签编译后补查。累计250记录：187相容、52撤回、9回退、2未运行。

## 2026-11-17 动物组15扩查第五批

- batch071实际查看猞猁悬空掌、羊最后方后蹄、犬抬掌3原图3观察，3条目标定位均唯一且相容。累计249记录：186相容、52撤回、9回退、2未运行；动物组15只剩1条当前可编译观察待查。

## 2026-11-17 动物组15扩查第四批

- batch070实际查看左侧大象轻抬前足、北极熊抬掌、猫抬腿3原图3观察，3条目标框均唯一覆盖题目所指肢体，定位相容。累计246记录：183相容、52撤回、9回退、2未运行。

## 2026-11-17 动物组15扩查第三批

- batch069实际查看犬抬掌、马最前腿、狐狸最后方掌3原图3观察：犬/狐狸2条定位相容；马目标框同时覆盖两条前腿，无法唯一对应单腿，1条撤回并回退原图。累计243记录：180相容、52撤回、9回退、2未运行。

## 2026-11-17 动物组15扩查第二批

- batch068实际查看犬闭眼、猴上举肢体、梅花鹿前伸腿：犬定位相容；猴工具缺少`coordinate_space`而不可用，原图回退哈希一致；鹿目标框同时覆盖两条前腿，无法唯一对应题目所指单腿，撤回观察并回退原图。累计240记录：178相容、51撤回、9回退、2未运行。14:55 UTC第三方API标签队列240/409（212暂定、28未解决），同一PID仍正常。

## 2026-11-17 动物组15扩查首批

- batch067实际查看羊最后方蹄、豹抬掌、马前伸悬空蹄3原图3观察，3条定位相容；围栏遮挡限制已记录。累计237记录：177相容、50撤回、8回退、2未运行。

## 2026-11-17 动物组13/14/15固定核查

- batch066实际查看马后侧前蹄、豹前侧前腿、狗后腿3原图3观察：马/豹2条相容；狗框横跨后躯及两条后腿，无法唯一对应单腿，1条撤回并冻结动物组15扩查。累计234记录：174相容、50撤回、8回退、2未运行。

## 2026-11-17 动物组10/11/12固定核查

- batch065实际查看狗闭眼、狐狸闭眼、斑马最前腿3原图3观察，3条定位相容；低清限制已记录。累计231记录：172相容、49撤回、8回退、2未运行。14:48 UTC第三方API标签队列215/409（191暂定、24未解决），进程仍正常。

## 2026-11-17 动物组8当前观察扩查闭合

- batch064实际查看猫蓝眼、猫睁眼、猫抬后掌3原图及可用观察：2条眼部定位相容；抬后掌工具unavailable且原图哈希一致。动物组8当前16条可编译记录均已核查，另4成员无可编译题，最终组验收仍为false。累计228记录：169相容、49撤回、8回退、2未运行。

## 2026-11-17 动物组8扩查第四批

- batch063实际查看犀牛最后方蹄、狗前迈腿、象后腿3原图3观察：犀牛/狗2条相容；象框同时覆盖两条后腿，无法唯一对应单腿，1条撤回。累计225记录：167相容、49撤回、7回退、2未运行。

## 2026-11-17 动物组8扩查第三批

- batch062实际查看牛前侧后蹄、豹最前掌、猫闭眼3原图3观察，3条定位相容。累计222记录：165相容、48撤回、7回退、2未运行。14:38 UTC标签队列176/409（157暂定、19未解决），进程仍正常。

## 2026-11-17 动物组8扩查第二批

- batch061实际查看豹最后方腿、狗闭眼、马最后方后蹄3原图3观察：豹/狗2条相容；马框选中较靠前斜向后蹄、漏掉最右侧更靠后后蹄，1条撤回。累计219记录：162相容、48撤回、7回退、2未运行。

## 2026-11-17 动物组8扩查首批

- batch060实际查看羚羊最前蹄、猫睁眼、幼象最后方腿3原图及可用观察：2条定位相容；幼象工具unavailable且原图哈希一致，未补造几何。累计216记录：160相容、47撤回、7回退、2未运行。

## 2026-11-17 动物组7/8/9固定核查

- batch059实际查看猫前迈腿、羚羊最后方腿、猫睁眼3原图3观察：猫腿与眼2条定位相容，猫眼两侧均眯起另标标签唯一性待核；羚羊框同时覆盖两条后腿1条撤回，冻结动物组8扩查。累计213记录：158相容、47撤回、6回退、2未运行。14:30 UTC标签队列148/409（131暂定、17未解决），进程仍正常。

## 2026-11-17 动物组5当前观察扩查闭合

- batch058实际查看犀牛抬掌和豹最前方腿2原图2观察，2条定位相容。动物组5当前17条可编译记录均已核查，另3成员无可编译题，最终组验收仍为false。累计210记录：156相容、46撤回、6回退、2未运行。

## 2026-11-17 动物组5扩查第五批

- batch057实际查看马前侧后蹄与鸡前侧爪2原图2观察，2条定位相容；低清及部分遮挡限制已记录。累计208记录：154相容、46撤回、6回退、2未运行；组5当前尚余2条记录待核。

## 2026-11-17 动物组5扩查第四批

- batch056实际查看羚羊最后方后肢、左侧马抬蹄、狗抬掌3原图3观察，3条定位相容；多主体限定已保留。累计206记录：152相容、46撤回、6回退、2未运行；组5当前尚余4条记录待核。

## 2026-11-17 动物组5扩查第三批

- batch055实际查看豹后侧前腿、袋鼠可见眼、左侧羚羊抬蹄3原图3观察，3条定位相容；铁丝网遮挡与多主体限定均已记录。累计203记录：149相容、46撤回、6回退、2未运行。

## 2026-11-17 动物组5扩查第二批

- batch054实际查看象最后方后肢、河马抬起后掌、鹿最后方后肢3原图3观察，3条定位相容；水面遮挡限制已记录。累计200记录：146相容、46撤回、6回退、2未运行。

## 2026-11-17 动物组5扩查首批

- batch053实际查看狗前伸腿、犀牛最后方后蹄、猪最后方后蹄3原图3观察，3条定位相容；宽框与低清限制已记录。累计197记录：143相容、46撤回、6回退、2未运行。14:21 UTC标签队列112/409（100暂定、12未解决），PID3391425仍存活无error。



## 2026-11-17 动物组4/5/6固定核查

- batch052实际查看马前肢/羚羊前蹄/鸡爪3原图3观察，2相容；羚羊蹄框及辅助点偏草地1撤回，冻结动物组5扩查。累计194记录：140相容、46撤回、6回退、2未运行。

## 2026-11-17 191条核查记录完整性审计

- record_audit_20261117T141906Z.json逐条核验51批/191题原图与观察SHA、题ID唯一性、助手来源、6回退及2未运行原图身份，汇总计数和45撤回列表一致；检查通过。仅证明记录完整性，不替代全量视觉验收或最终发布。

## 2026-11-17 动物组1当前观察扩查闭合

- batch051实际查看狗/鹰隐藏眼题2原图2观察，辅助证据相容且未伪造隐藏目标。动物组1当前16记录全部核查，另4成员无可编译题，最终验收false。累计191记录：138相容、45撤回、6回退、2未运行。

## 2026-11-17 动物组1扩查第四批

- batch050实际查看熊抬掌/猩猩举肢/兔眼3原图3观察，定位相容；猩猩多主体原题唯一性另标待核。累计189记录：136相容、45撤回、6回退、2未运行。

## 2026-11-17 动物组1扩查第三批

- batch049实际查看猫头鹰睁眼/象后肢/蜥蜴隐藏眼题3原图3观察，3相容；隐藏眼题仅绘可见辅助证据，未补造隐藏眼。累计186记录：133相容、45撤回、6回退、2未运行。14:15 UTC标签队列93/409（84暂定、9未解决），进程存活无error。

## 2026-11-17 动物组1扩查第二批

- batch048实际查看象前足/熊前掌/猫悬垂前肢3原图3观察，定位相容；猫另有后足部分垂出，原题唯一性单列标签待复核，不能直接接收训练。累计183记录：130相容、45撤回、6回退、2未运行。

## 2026-11-17 大图查看限制处理

- apes064原图/观察均3840×2160，使用保持比例的临时JPEG查看副本成功核查，原资产未改；batch047右侧主体最后方后肢框相容。累计180记录：127相容、45撤回、6回退、2未运行。14:13 UTC标签队列85/409（76暂定、9未解决），PID3391425仍存活无error。

## 2026-11-17 动物组1扩查首批

- batch046实际查看马/狗/持细枝猴3原图及可用观察：2相容、1原图回退哈希一致。累计179记录：126相容、45撤回、6回退、2未运行。apes064图像工具输出被截断未能查看，不写审核结论，留待下一批。

## 2026-11-17 动物工具固定抽查启动

- batch045实际查看人耳/马/熊/羚羊4原图4观察，3相容；马后蹄框落地面1撤回，冻结animal_group001扩查（与人物组1分开）。累计176记录：124相容、45撤回、5回退、2未运行。

## 2026-11-17 工具组101当前记录核查闭合

- batch044核查最后4记录：2题工具尚未运行仅原图占位，单列not_run_verified；耳body框合并长耳环1撤回，screen耳框1相容。组101当前26记录全部检查，但2工具未运行、7成员无编译题，最终验收false。累计172记录：121相容、44撤回、5回退、2未运行，不能把172均称已执行工具观察。

## 2026-11-17 工具组101扩查第五批

- batch043实际查看咬链睁眼与马尾耳廓2原图4观察：2眼相容，2耳框偏下误覆饰物/脸颈撤回。累计168题：120相容、43撤回、5回退；组101尚余4题。

## 2026-11-17 工具组101扩查第四批

- batch042实际查看持伞者垂下手臂与搅拌者扶杯手2原图4观察，4定位相容；窄框、截断及粗定位限制记录。累计164题：118相容、41撤回、5回退。

## 2026-11-17 工具组101扩查第三批

- batch041实际查看幼儿牙刷手与船上男子耳朵2原图：2手观察相容，1耳框落颈部撤回，1明确unavailable且原图哈希一致。累计160题：114相容、41撤回、5回退；组101扩查继续。

## 2026-11-17 工具组101扩查第二批

- batch040实际查看鬼脸闭眼与投手握球手2原图4观察，4相容。累计156题：112相容、40撤回、4回退；组101当前26题尚未全部核完。

## 2026-11-17 工具组101扩查首批

- batch039实际查看国旗同侧眼与回头睁眼2原图4观察，4相容，国旗辅助点与低清限制已记录。累计152题：108相容、40撤回、4回退；组101扩查继续。

## 2026-11-17 工具组100/101/104固定核查

- batch038实际查看3原图4观察：闭眼及耳廓2相容；镜中自拍2题虽目标手框相容，但人体点落在洗手台，撤回并冻结组101整组扩查。累计148题：104相容、40撤回、4回退。标签有效性与工具错误分开。

## 2026-11-17 工具组96/99固定样本核查

- batch037实际查看握缰绳手与多耳钉耳廓2原图4观察，4题定位相容；耳钉辅助点不称真实解剖关节点。累计144题：102相容、38撤回、4回退。标签API队列继续独立运行，未启动训练。

## 2026-11-17 工具组94/95固定样本核查

- batch036实际查看闭眼与轮椅举球2原图4观察，4题定位相容，举球宽框与低清限制保留。累计140题：98相容、38撤回、4回退。

## 2026-11-17 工具组92当前快照扩查闭合

- batch035实际查看足球后脚原图2观察，2相容。组92当前20题/10源图均核查，另10成员无可编译题，最终组验收false。累计136题：94相容、38撤回、4回退。

## 2026-11-17 工具组92扩查第四批

- batch034实际查看老人耳廓及女孩手链腕2原图4观察，目标相容，耳框局部覆盖限制已记录。累计134题：92相容、38撤回、4回退。

## 2026-11-17 工具组92扩查第三批

- batch033实际查看琴颈手与持冲浪板2原图4观察：2琴颈手相容，2持板题误框空闲手而撤回，隐藏手不补造几何。累计130题：88相容、38撤回、4回退。

## 2026-11-17 工具组92扩查第二批

- batch032实际查看可见耳廓及冲浪前脚2原图4观察，4题定位相容。累计126题：86相容、36撤回、4回退，组92扩查尚未完成。

## 2026-11-17 工具组92扩查首批

- batch031实际查看冲浪板尾脚与男子耳廓2原图4观察：2脚目标相容但保留低清粗定位限制，2耳框偏颈部撤回。累计122题：82相容、36撤回、4回退。

## 2026-11-17 工具组91当前快照扩查闭合

- 逐题集合核对确认组91当前22题/11源图均有实际审核记录，组内结果{'view_consistent': 13, 'withdraw_observation': 9}。尚无可编译题成员保留在summary，最终组验收false；仅当前观察快照闭合，不代表全量数据交付。

## 2026-11-17 33生成题完成并接续409原题

- generated_question_retry_v1完成33项：30暂定、3未解决，进程退出；completion_audit.json核验图像/队列/源码/计划及逐项标签schema，仍非最终接收。assistant_review_retry_v4在tmux full-review-retry-v4-20261117T1349启动409原题复核，4并发；此前启动前核验与627队列无重复。继续保留生成题与原题分离，无训练。

## 2026-11-17 工具组91扩查第五批

- batch030实际查看两耳廓原图4观察，4题定位相容。累计118题：80相容、34撤回、4回退；原工具和标签来源均保留。

## 2026-11-17 工具组91扩查第四批

- batch029实际查看滑板脚与牙线闭眼2原图4观察：滑板目标限定无法唯一确认2撤回并要求标签核查，闭眼2相容。累计114题：76相容、34撤回、4回退。

## 2026-11-17 工具组91扩查第三批

- batch028实际查看2原图4观察：双眼眯起无法确认唯一睁眼2题撤回并标记标签有效性待核，耳框偏耳钉2题撤回。累计110题：74相容、32撤回、4回退；机器观察不作独立答案证据。

## 2026-11-17 工具组91扩查第二批

- batch027实际查看讲话男子耳廓及棒球手套2原图4观察：2耳框偏下撤回，2手套目标相容。累计106题：74相容、28撤回、4回退，原始工具记录不覆盖。

## 2026-11-17 工具组91扩查首批

- batch026实际查看回力球抬脚及耳钉耳廓2原图4观察，4题定位相容。累计102题：72相容、26撤回、4回退，组91扩查尚未完成。

## 2026-11-17 98条工具审核记录一致性核验

- record_audit_20261117T1342Z.json核验98条唯一题ID、公共输入与实际观察图哈希、4条原图回退字节一致、助手来源/未接受标记、26条撤回清单与summary复算全部通过。这是记录完整性检查，不代替视觉判断或全量验收；后续发布仍需应用撤回。

## 2026-11-17 工具组91/92/93核查

- batch025核查4观察：闭眼screen误选另一眼1撤回，耳框偏脸2撤回，睁眼1相容；组91/92扩查队列已冻结。累计98题：68相容、26撤回、4回退。组91原图已在前批实际查看，本批哈希一致复用，不重复认定全量通过。

## 2026-11-17 工具组87/89/91固定样本核查

- batch024实际查看3原图4观察：灰衣羽毛球持拍手2题及两闭眼body观察相容。累计94题：67相容、23撤回、4回退；未查配对观察仍保留待查状态，不将单题核验当整组通过。

## 2026-11-17 后续409原题复核启动前核验

- assistant_review_retry_v4的409图、队列、源码与计划绑定全部核验通过，与刚完成627队列ID交集为0。launch_preflight_20261117T1338Z.json保存检查；仍未启动，等待当前33生成题完成并核验后顺序执行，不增加并发。

## 2026-11-17 工具组84当前快照扩查闭合

- batch023实际查看网球后抬腿原图2观察，2相容。组84当前快照28题/14源图全部核查，另6成员无可编译题，最终组验收false。累计90题：63相容、23撤回、4回退；原图与观察哈希保存。

## 2026-11-17 工具组84扩查第六批

- batch022实际查看2耳图及3渲染：2定位相容但记录覆盖/暗光限制，1漏大部分耳廓而撤回，1原图回退哈希核验。累计88题：61相容、23撤回、4回退；组84待尾项。

## 2026-11-17 工具组84扩查第五批

- batch021实际查看捕手迈步与男子眨眼2原图4观察，4题定位相容。累计84题：59相容、22撤回、3回退，组84待余项；后台33生成题复核独立继续。

## 2026-11-17 627复核完成并接续33生成题

- assistant_review_retry_v3完成627项：517暂定、110未解决，原进程退出；completion_audit.json核验全部图像、队列/源码/计划绑定、逐项标签与暂定schema，未视为最终视觉接收。后续33张existing_api_generated_question复核在tmux full-generated-retry-v1-20261117T1334启动，4并发，独立run generated_question_retry_v1；不混入原题成绩，不新增训练。

## 2026-11-17 后续33张生成题复核启动前核验

- generated_question_retry_v1的33图、队列、源码与计划绑定全部核验通过，launch_preflight_20261117T1333Z.json保留实际检查。全部是existing_api_generated_question，非原始benchmark题，未输入旧答案。当前627任务626项完成且PID3357890仍存活，尚未启动33项，维持最多4并发。

## 2026-11-17 工具组84扩查第四批

- batch020实际查看台面手与飞盘运动原图及4观察：台面手2相容；飞盘图两脚似均离地，工具选择较低脚不能满足接地条件，2撤回并要求发布核对原题有效性。累计80题：55相容、22撤回、3回退。

## 2026-11-17 工具组84扩查第三批

- batch019实际查看辫发耳廓与男孩睁眼原图及4观察：耳框偏耳饰、眼框偏眉毛，4题撤回。累计76题：53相容、20撤回、3回退；保持原标签与观察处置独立。

## 2026-11-17 工具组84扩查第二批

- batch018实际查看2原图3渲染：3题耳框偏颈部或头发而撤回，1题原图回退哈希核验。累计72题：53相容、16撤回、3回退；保留旧run与助手来源。

## 2026-11-17 工具组84扩查首批

- batch017实际查看持罐闭眼与黑白耳廓原图及4观察，目标定位相容，记录遮挡点与头框范围限制。累计68题：53相容、13撤回、2回退，组84扩查未完成。

## 2026-11-17 工具组82与84核查及扩查冻结

- batch016实际查看2原图4观察：3相容；海盗帽旧body观察头部参考框仅含帽顶，1题撤回并冻结组84扩查。累计64题：49相容、13撤回、2回退。后台13:27Z为610/627且进程存活，未新增API并发。

## 2026-11-17 工具组59与73固定样本核查

- batch015实际查看轮椅控球与捕手握球两原图和4观察，目标相容；保留轮椅遮挡结构点限制。累计60题：46相容、12撤回、2回退。13:25Z后台605/627，PID3357890现场存活，未启动额外API或训练。

## 2026-11-17 全198组工具固定样本状态清点

- fixed_sample_ledger_20261117T1325Z.json覆盖105人物组及93动物组，保留无可编译题和未生成观察，未跳过失败项作验收。当前已完成overlay快照状态为{"sample_reviewed": 11, "no_compiled_question": 69, "pending_visual_review": 118}；状态只对应该快照，后续标签/工具补齐须增量重建，final_group_accepted均false。后台PID3357890现场存活。

## 2026-11-17 工具组57当前快照扩查闭合

- batch014实际查看老棒球卡原图和2观察，目标定位相容。组57当前快照24题全部实际核查，来自12源图；其余8成员尚无可编译题，最终组验收仍未完成。累计56题：42相容、12撤回、2回退，summary保存缺项身份。

## 2026-11-17 工具组57扩查第五批

- batch013实际查看耳廓与持弓两原图和4渲染：耳框偏耳饰/颈部2题撤回；持弓目标虽正确但肩参考点落按弦手，另2题撤回。累计54题：40相容、12撤回、2回退。原标签与工具质量分别处置，组57尚待尾项。

## 2026-11-17 工具组57扩查第四批

- batch012实际查看可见耳及睁眼两原图与4渲染，目标相容；记录耳框覆盖不完整与暗光限制，不提升为人工真值。累计50题：40相容、8撤回、2回退；组57扩查待尾项。

## 2026-11-17 工具组57扩查第三批

- batch011实际查看餐桌闭眼及辫发耳廓原图与4工具图：2定位相容，2框偏眼下/耳饰撤回。累计46题：36相容、8撤回、2回退；组57仍待扩查尾项。

## 2026-11-17 工具组57扩查第二批

- batch010实际查看男子耳廓与起跑撑地手原图和3张工具渲染：3题相容，1不可用观察原图哈希一致。累计42题：34相容、6撤回、2回退；组57尚未验收完成。

## 2026-11-17 工具组57扩查首批

- batch009实际查看2原图4工具观察：网球样本误选垂下的另一手，2题撤回；自拍眼睛定位2题相容，标签唯一性仍独立核查。累计38题：31相容、6撤回、1回退，组57扩查未完成。

## 2026-11-17 工具组57发现闭眼错框并冻结扩查

- batch008实际查看组41水球抬臂及组57闭眼原图与4渲染：2相容、2闭眼框偏鼻梁撤回。累计34题：29相容、4撤回、1回退。group057_expansion.json冻结整组与当前观察/输入哈希，待扩查；不改旧run，不将工具错框等同标签无效。

## 2026-11-17 工具组38与39固定样本核查

- batch007实际查看网球持拍与触摸牛头场景的原图及4工具渲染，目标和主体相容。累计30题：27相容、2撤回、1回退，保留原图与观察哈希，无最终接收或训练。

## 2026-11-17 工具组28与36固定样本核查

- batch006实际查看滑冰后抬腿与双人持遥控器场景的原图及4张工具渲染，目标/主体相容。累计26题：23相容、2撤回、1回退；低分辨率滑冰图继续保留机器几何来源，无最终接收或训练。

## 2026-11-17 工具组17与27固定样本核查

- batch005实际查看2原图及4张不同工具渲染：耳廓与耳饰区分、闭眼目标均相容。累计22题：19相容、2撤回、1回退，未最终接受。后台627任务13:14Z完成567项（468暂定、99未解决），进程现场存活。

## 2026-11-17 工具固定样本继续核查

- batch004实际查看组8发球运动员与组14持拍男子的原图及4张工具观察，4题相容。累计18题：15相容、2撤回、1真实原图回退；仅为当前工具抽查进度，不代表全量验收。13:13Z后台627复核完成563项（466暂定、97未解决），PID3357890现场存活，未新增API并发或训练。

## 2026-11-17 工具组1当前可用观察扩查完成

- 实际查看4原图及8工具文件，新增8条观察相容。累计14题：11相容、2撤回、1真实原图回退。组1当前快照7源图全部观察已查，但另13成员尚无可编译题，组级最终验收不能标完成；后续标签/工具补齐后增量核对，不重做相同哈希观察。后台PID3357890现场存活。

## 2026-11-17 工具组1扩查第二批

- 实际查看2原图及3成功渲染；新增4题处置：1旧耳框落耳饰而撤回、1原图回退哈希验证、2闭眼观察相容。累计6题核验、2条撤回，组1扩查尚未完成。13:08Z后台540/627，446暂定/94未解决，PID3357890现场存活。

## 2026-11-17 实际工具观察核查开始

- 固定人物组1样本实际查看原图及body/screen两张工具图：旧body目标在额头，记录withdraw_observation；修复screen闭眼定位相容。tool_visual_review_v1保留哈希与公共输入，冻结本组完整扩查队列，尚未完成该组或全量工具核验。最终发布必须将撤回观察回退原图，不修改旧run。组3样本工具缺项仍待342任务，不冒充审核通过。后台627 PID3357890现场存活。

## 2026-11-17 审核检查点已提交，推送超时

- 本地检查点5fc86fdeca27572ce9aac3a94c56d77883ca9d10已保存249图核查、57份修订、v4审计及445项完整测试。正常push在30秒上限退出124，无成功回执；不能声称远端已同步。NAS/本地提交保留，后台标签未受影响，13:05Z为529/627。后续正常核验远端并重试，不reset或force。

## 2026-11-17 修订审核检查点完整测试

- 完整unittest 445项通过（39.170秒），日志及哈希保存verification_20261117T1302Z；文档diff检查通过。准备保存249图修订审核检查点，仅提交本任务审核与文档，不纳入两个历史实验日志改动；全量任务仍未完成。

## 2026-11-17 修订249图来源与编译审计

- v4核验249图及标签哈希、审核来源、57份助手修订，原题均未改写；可编译100题，保留不合格项，非最终接受。初次审计误读编译返回结构的id字段报错，未写产物，移除该错误读取后完整重算通过。已完成快照队列ID集合闭合，运行中及后续队列不在此范围。12:59Z后台507/627，PID3357890现场存活。

## 2026-11-17 已完成批次修订标签249图核查闭合

- batch042实际查看尾组5图：4相容、1近远侧修订（雪地马左后腿为远侧，原题编译通过）。当前已完成API批次的249张修订暂定标签全部完成逐图核查：80相容、57助手修订、112未解决，ID集合与冻结队列完全一致。此为该快照核查闭合，不代表最终接收或全量完成；运行中627及后续队列另待处理。后台PID3357890现场存活。

## 2026-11-17 修订标签第四十一批复核

- batch041实际查看6图：2相容、1修订（可见右耳被误标为遮挡左耳，编译2题通过）、3未解决（羊腿、象鼻腿错框、双脚悬空）。累计244唯一图：76相容、56修订、112未解决。12:57Z后台495/627，406暂定/89未解决，PID3357890现场存活。

## 2026-11-17 修订标签第四十批复核

- batch040实际查看6图：3相容、1冰鞋框修订（编译2题通过）、2未解决（腿归属与髋参考）。累计238唯一图：74相容、55修订、109未解决。后台PID3357890现场存活。

## 2026-11-17 修订标签第三十九批复核

- batch039实际查看6图：2相容、4定位/肢体归属未解决。累计232唯一图：71相容、54修订、107未解决。12:55Z后台487/627，398暂定/89未解决，PID3357890现场存活。

## 2026-11-17 修订标签第三十八批复核

- batch038实际查看6图：2相容、1耳框修订（编译2题通过）、3马腿目标/归属未解决。累计226唯一图：69相容、54修订、103未解决。后台PID3357890现场存活。

## 2026-11-17 修订标签第三十七批复核

- batch037实际查看6图：4相容、2未解决（肩参考及鬣蜥眼框）。累计220唯一图：67相容、53修订、100未解决。12:52Z后台479/627，391暂定/88未解决，PID3357890现场存活。

## 2026-11-17 修订标签第三十六批复核

- batch036实际查看6图：3相容、1侧别修订（背向女子左手持话筒，编译2题通过）、2未解决（草遮蹄及迈步目标错误）。累计214唯一图：63相容、53修订、98未解决。后台PID3357890现场存活。

## 2026-11-17 修订标签第三十五批复核

- batch035实际查看6图：1相容、1侧别/眼框修订（编译2题通过）、4未解决（髋肩参考、主体框、低清眼睛）。累计208唯一图：60相容、52修订、96未解决。12:51Z后台472/627，384暂定/88未解决，PID3357890现场存活。

## 2026-11-17 修订标签第三十四批复核

- batch034实际查看6图：2相容、1侧别修订（犀牛左后蹄，原题编译通过）、3未解决（脚裁切、肩参考、镜像推断）。累计202唯一图：59相容、51修订、92未解决。后台PID3357890现场存活。

## 2026-11-17 修订标签第三十三批复核

- batch033实际查看6图：2相容、3几何修订（闭眼框及2耳框，编译6题通过）、1未解决（耳廓遮挡）。累计196唯一图：57相容、50修订、89未解决。12:48Z后台463/627，377暂定/86未解决，PID3357890现场存活。

## 2026-11-17 修订标签第三十二批复核

- batch032实际查看6图：4修订（4耳框，其中草帽女子左耳改右耳，编译8题通过）、2未解决（扭转腿归属、双眼眯起）。累计190唯一图：55相容、47修订、88未解决。后台PID3357890现场存活；未启动训练。

## 2026-11-17 修订标签第三十一批复核

- batch031实际查看6图：2相容、4未解决（手框与球混淆、交叠腿、接地限定、肩参考缺失）。累计184唯一图：55相容、43修订、86未解决。12:46Z后台459/627，374暂定/85未解决，PID3357890现场存活。

## 2026-11-17 修订标签第三十批复核

- batch030实际查看6图：1相容、2几何修订（耳框及闭眼框，编译4题通过）、3未解决（象腿、髋参考、曲棍球脚目标）。累计178唯一图：53相容、43修订、82未解决。后台PID3357890现场存活，继续保留助手来源与原始记录。

## 2026-11-17 修订标签第二十九批复核

- batch029实际查看6图：3相容、3未解决（髋腿归属、髋参考、闭眼框偏上）。累计172唯一图：52相容、41修订、79未解决。12:45Z后台454/627，369暂定/85未解决，PID3357890现场存活，未新增API并发。

## 2026-11-17 修订标签第二十八批复核

- batch028实际查看6图：4相容、2未解决（单板髋参考/行进方向及耳框）。累计166唯一图：49相容、41修订、76未解决，未最终接收。后台PID3357890现场存活，未新增API任务或训练。

## 2026-11-17 修订标签第二十七批复核

- batch027实际查看6图：3相容、2修订（讲台主体衣色、大象最靠后腿错框，编译3题通过）、1髋参考未解决。累计160唯一图：45相容、41修订、74未解决。12:43Z后台444/627，362暂定/82未解决，PID3357890现场存活。

## 2026-11-17 修订标签第二十六批复核

- batch026实际查看6图：1相容、4耳廓几何修订（编译8题通过）、1未解决（肩在画外）。累计154唯一图：42相容、39修订、73未解决。修订为助手估计，非人工真值；后台PID3357890现场存活。

## 2026-11-17 修订标签第二十五批复核

- batch025实际查看6图：2相容、1修订（轮滑伸直腿从左改右，框点纠正，编译2题通过）、3未解决（肩髋参考缺失及耳框）。累计148唯一图：41相容、35修订、72未解决。后台PID3357890现场存活，12:40Z为431/627；未启动训练。

## 2026-11-17 修订标签第二十四批复核

- batch024实际查看6张全图：3相容、3未解决（戒指证据、攀岩腿归属、耳与耳饰框）。累计142唯一图：39相容、34修订、69未解决，未最终接收。12:39Z后台428/627，349暂定/79未解决，PID3357890现场存活；未新增API并发或训练。

## 2026-11-17 修订标签第二十三批复核

- batch023实际查看6图：2相容、2耳廓几何修订（编译4题通过）、2未解决（脚目标/身份、耳框）。累计136唯一图有效处置36相容、34修订、66未解决。12:34Z后台406/627（330暂定、76未解决），现场进程存活。

## 2026-11-17 修订标签第二十二批复核

- batch022实际查看6图：3相容、3修订（睁眼侧别及两项耳廓框，编译6题通过）。累计130唯一图有效处置34相容、32修订、64未解决；不冒充最终接收。后台标签PID3357890现场存活。

## 2026-11-17 修订标签第二十一批复核

- batch021实际查看6图：1相容、3耳廓几何修订（编译6题通过）、2配对未解决（肩/髋参考缺失）。累计124唯一图有效处置31相容、29修订、64未解决。12:32Z后台401/627（327暂定、74未解决），PID3357890现场存活。

## 2026-11-17 修订标签第二十批复核

- batch020实际查看6图，3相容、1修订（网球白护腕为左腕及目标框，编译2题通过）、2配对条件未解决（髋参考缺失、水下目标）。累计118唯一图有效处置30相容、26修订、62未解决；保留原题，不伪造隐藏几何。后台标签PID3357890现场存活。

## 2026-11-17 修订标签第十九批复核

- batch019实际查看6图：2相容、1修订（女子左闭眼及框，编译2题通过）、3未解决（猫眯眼、交叉腿、板头方向）。累计112唯一图有效处置27相容、25修订、60未解决。12:30Z后台390/627（318暂定、72未解决），现场进程存活。

## 2026-11-17 修订标签第十八批复核

- batch018实际查看6图，2相容、4未解决（侧转肩臂、耳框、单板行进方向）。累计106唯一图有效处置25相容、24修订、57未解决；继续保留未解决具体原因，不自动重试同题。后台PID3357890现场存活。

## 2026-11-17 修订标签第十七批复核

- batch017实际查看6图，1相容、2修订（右闭眼及左耳几何，编译4题通过）、3未解决（错后腿目标、缺肩参考、犬前后肢混淆）。累计100唯一图：23相容、24修订、53未解决。12:27Z后台375/627（306暂定、69未解决），现场进程存活。

## 2026-11-17 修订标签第十六批复核

- batch016实际复核6图：1相容、3修订（熊/象近远侧及女子耳廓框，编译4题通过）、2未解决（低清及草遮足底）。累计94唯一图有效处置22相容、22修订、50未解决；未最终接收。后台标签PID3357890现场存活，未改变并发或启动训练。

## 2026-11-17 修订标签第十五批复核

- batch015实际复核6图：1相容、2修订（男子左耳及羚羊远侧右前腿，编译3题通过）、3未解决（耳框、错爪目标、低清后腿）。累计88唯一图有效处置21相容、19修订、48未解决；仍非最终接受。12:24Z后台364/627，298暂定/66未解决，现场进程存活。

## 2026-11-17 修订标签第十四批复核

- batch014实际查看6图：1相容、2修订（可见左耳及白护腕左手，编译4题通过）、3未解决。累计82唯一图：20相容、17修订、45未解决。
- ext_59c9127f61fc912b2d03虽绑定身份已修复，生成问题用横坐标较大定义眼睛，screen配对存在直接给出关系风险；最终发布必须隔离此配对，不用此前编译成功替代科学验收。后台API进程现场存活。

## 2026-11-17 修订标签第十三批复核

- batch013实际复核6图，3相容、3未解决（髋肩锚点缺失、前伸腿定位/身份）。累计76唯一图有效处置19相容、15修订、42未解决；不新增API重试。12:21Z后台356/627（291暂定、65未解决），现场进程存活。

## 2026-11-17 修订标签第十二批复核

- batch012实际查看6图：2相容、2修订（河马右前蹄和耳廓框，编译3题通过）、2未解决（缺肩参考、侧转腿身份）。累计70唯一图有效处置16相容、15修订、39未解决；保留助手来源，最终接收未完成。后台PID3357890现场存活。

## 2026-11-17 修订标签第十一批复核

- batch011实际复核6图，1相容、1助手纠正（犀牛右后腿，原题编译通过）、4未解决（远近侧/侧转身份/原题upright语义）。有效口径累计64图：14相容、13修订、37未解决，仍非最终接收。
- 12:19Z后台346/627（281暂定、65未解决），PID3357890现场存活，error=null。

## 2026-11-17 修订标签第十批复核

- batch010实际查看6图，2相容、2助手纠正（冲浪前脚左、睁眼右及目标几何，均编译2题通过）、2未解决（髋锚点/定位）。有效口径累计58唯一图：13相容、12修订、33未解决；旧审计v3仅覆盖此前52图，不冒充新增批验收。后台API进程存活，未新开API并发。

## 2026-11-17 检查点提交与远端同步待确认

- 本地检查点c5e2520保存52项修订复核及来源审计，完整测试445项通过。push在30秒上限退出124、无成功回执，不能声称GitHub备份完成；NAS和本地提交已保留。后续先核对远端SHA，再正常重试推送，不reset或force。后台627 API不受影响，12:16Z为334/627，现场进程存活。

## 2026-11-17 修订进展来源核验及完整测试

- correction_compilation_audit_v3绑定52项有效复核、10份助手修订和全部父来源；可编译14题，闭眼题配对仍不合格。后续几何处置覆盖旧未解决记录但不覆盖原始记录；最终接受仍为0。
- 本次完整unittest 445项通过（28.245秒），日志及哈希在verification_20261117T1215Z。准备提交已完成审核/审计检查点，不声称全量交付；后台627任务和后续队列不受影响。

## 2026-11-17 三项明确耳框错误已修正

- geometry_resolutions001重新实际查看3张已复核原图，修正耳廓框、头框/参考中心，保留原侧别/问题；全部validate_label及make_pairs通过，生成6题。坐标明确为助手估计，父API和旧未解决记录保留。
- effective_review_summary按后续修订覆盖旧处置：52唯一复核中11相容、10助手修订、31未解决；不是新增3图或最终接收。旧summary保留原batch口径。后台12:13Z为319/627（260暂定、59未解决），进程现场存活。

## 2026-11-17 修订标签第九批复核

- batch009实际复核6项，累计52项：本批2相容、4未解决（目标不明确、近远侧解释、长毛遮挡、耳框落脸颊）。当前11相容、7助手修订、34未解决，均未冒充最终接收。后台627标签进程现场存活；后续修订、工具及发布继续待完成。

## 2026-11-17 修订标签第八批复核

- batch008实际查看6张原图，累计46项：本批1相容、5未解决（耳框偏移、原题对象不符、近远侧冲突、低清前脚）。保存当前标签和图像哈希，不自动重试或接受。后台标签任务仍存活，后续修订复核、工具缺项及发布继续待完成。

## 2026-11-17 修订标签第七批复核

- batch007实际复核6项，累计40项：本批1相容、1助手纠正（象右后腿及眼耳侧别，原题编译通过）、4未解决（锚点缺失、隐藏手、背胸误认、耳框）。保留来源，不重复API重试。
- 后台PID3357890现场存活，12:09Z为299/627（244暂定、55未解决），error=null；最终发布与工具复核尚未完成。

## 2026-11-17 修订标签第六批复核

- batch006实际复核6项，累计34项：本批2相容、1助手纠正（犀牛右后蹄，原题编译1题通过）、3未解决（近远侧及肢体归属冲突）。所有助手修订保留父标签哈希和机器来源，仍未最终接收。未新增API重试。

## 2026-11-17 第五项修订编译检查及配对限制

- correction_compilation_audit_v2覆盖5项助手修订：全部标签格式及来源通过，前4项生成6题；新增闭眼题虽原题左眼答案可辨，但修正目标中心接近已有头部参考点，make_pairs按现有歧义门槛返回0题。保留修订，不移动框点来凑配对，不计为配对已接收。
- 12:07Z后台标签任务290/627（236暂定、54未解决），PID3357890现场存活，error=null。

## 2026-11-17 修订标签第五批实际复核

- batch005新增6项原图复核，累计28项：本批1相容、1助手纠正（闭眼题左眼及目标框）、4未解决（耳框仍偏移、动物近远侧冲突）。不覆盖API标签，修订坐标明确为助手估计，仍待最终编译/验收。
- API标签任务PID3357890现场存活；未增加API并发，未启动训练。既有4项修订编译审计不覆盖本次新增修订，下一步补做编译核验。

## 2026-11-17 助手修订编译核验通过

- 4份助手修订均通过现有validate_label及make_pairs，生成6题；父标签/原图来源和修订哈希核对，无覆盖旧记录，evidence_verified=false/human_review=false。6题公共问题与已完成覆盖层相同，因此无需仅因答案纠正重跑工具；仍须检查工具图质量。
- correction_compilation_audit.json记录逐题来源及编译结果。当前22项视觉复核不等于全量接收；其余变化标签、后台627及后续API、发布仍未完成。后台PID3357890现场存活，261/627（212暂定、49未解决）。

## 2026-11-17 修订标签第四批复核

- batch004新增6项实际复核，累计22项；本批2相容、1助手纠正（耳饰右耳及耳框估计）、3未解决（错投手脚目标、低清冲浪及步行腿）。保留助手估计来源与父标签哈希，不新增API重试。保存时元组格式错误已修复，复用已写修订文件并核对来源；22条唯一计数通过。

## 2026-11-17 修订标签第三批复核

- batch003实际复核6项，累计16项：本批1项相容、1项助手纠正（羚羊前腿远近与侧别）、4项未解决，含错耳目标、缺髋锚点、鸡腿身份和原题/手臂不一致。助手修订保留来源及哈希，不改API原记录；不新增重试。

## 2026-11-17 修订标签第二批复核及2项助手纠正

- revised_label_review_v1/batch002实际查看6项，累计10项：本批1项相容、3项仍未解决、2项明确侧别反转保存助手修订（鹰隐藏眼、人物可见耳）。原API文件未改，assistant_corrected保留父标签/图像哈希、真实Codex来源及evidence_verified=false，不伪造人工或API一致。
- 修订版仍provisional，待最终合并；未新增API重试。猴主体不唯一及北极熊字段冲突继续隔离。

## 2026-11-17 首批修订标签实际复核

- revised_label_review_v1/batch001.jsonl实际查看4项完成修订及原图，全部保留未解决：裁切蹄可见性、后蹄错目标、猿后腿交叉身份、象前腿身份依据不足。记录绑定当前修订哈希，不能沿用API暂定通过作为接收。
- 不启动同题无限重试；这些处置需进入最终标签/组审批覆盖。270变化项中249暂定候选，本次核查其中4项，后续仅核查剩余且最终版本已冻结项。背景627任务不受影响。

## 2026-11-17 视觉审核与已完成修订来源对齐

- review_alignment_20261117T1155Z对齐5837库存：1893历史复用、1560已有视觉记录仍绑定当前标签、270标签已变化、2114未逐张检查（按冻结组抽查政策处理，不等同缺标或自动接受）。原图身份无变化。
- 270项变化清单及旧审核记录单独保存，不能用旧标签的视觉检查直接批准新标签；只对最终变化项做必要复核。该对齐只针对已完成覆盖层，不含仍运行627项及未运行33/409/1。
- 后台627项PID3357890现场存活，237/627（193暂定、44未解决），无记录错误。后续工具API及最终发布仍未执行。

## 2026-11-17 缺项候选完整记录核验通过

- candidate_completion_audit.json核对全部176候选：54复用来源哈希、122新增记录/61检测键，题目/图像身份、候选图哈希及实际检测来源均通过；API配置候选绑定与实际文件一致。PID3368551已退出，工具API尚未执行，不冒充工具成功。
- 627标签任务PID3357890现场存活，最新228/627（187暂定、41未解决），error=null；后续33/409/1及342工具队列仍未运行。当前源码、审计与准备资产保存，最终修订核验/发布待续。

## 2026-11-17 176肢体候选完成，工具API准备就绪

- candidates_status=complete，54份历史复用、122份问题记录完成（61次新检测计算，配对共享）；PID3368551已退出，无本任务GPU驻留。实际API调用0。
- 原API入口prepare已通过，342题配置及176候选哈希冻结于缺项run/api_v1；尚未执行smoke/full，不增加当前627标签任务的API并发。后续先真实smoke核验，再全量执行。

## 2026-11-17 新入口完整测试通过

- 新增仅补缺项入口后完整unittest 445项通过，38.995秒；日志、命令及四个改动源码/测试哈希保存在repair_v2/verification_20261117T1152Z。
- 现库存哈希与既有隔离审计/合并快照一致，5837唯一源图及19项训练隔离保持不变。候选任务仍运行，最近106/122待计算题已完成，另54份复用；不是最终工具观察。

## 2026-11-17 缺项候选真实GPU运行及部分核验

- tmux full-missing-candidates-20261117T1149，host pengxingchen-91，PID3368551现场存活；使用GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2。176肢体问题中54份复用，122份进入计算队列；同图同目标类别缓存复用，不能把问题数当独立检测次数。
- 11:50:52Z部分审计：68份complete候选（54复用、14新写），逐项题目/图像身份、候选图哈希及actual_tool=true/is_gold=false通过。candidate_partial_audit.json保存现场结果，非最终完成。头部及选择/渲染API尚未运行。
- 当前627标签API PID3357890亦现场存活，未新增API并发。最终整体验收和新增入口完整测试仍待完成。

## 2026-11-17 仅补缺项入口完成并启动候选准备

- 新增prepare_missing_human_tools.py，冻结342题独立run：artifacts/runs/20261117T114900Z_pengxingchen-91_full_missing_human_tools_v1。严格核对缺项全集、原图/问题身份、公共字段及旧资源配置，不重试旧失败，不改历史runner。新增测试覆盖改题、答案字段、错路由、非缺项和重复ID，相关测试通过；新增代码后最终完整unittest待重跑。
- tmux full-missing-candidates-20261117T1149启动原候选入口，176肢体题优先复用缓存，实际加载前由入口查空卡，最多一张；无卡记录resource_blocked并退出，无等待器。166头部及肢体API尚未运行，不能超出当前标签任务四并发。日志和启动脚本在run内。

## 2026-11-17 342题缺项公共输入已冻结

- missing_tools_20261117T1148Z：171源图/342题，176肢体V3、166头部像素API。与当前627及后续33/409/1标签队列无源图重叠；输入与完成修订快照逐题一致，不含监督标签或审核几何。仅准备，未运行。
- 现有prepare_full_human_tool_repairs默认还会收集旧头部失败，本次必须限定not_run缺项，避免重复旧调用。下一步适配独立missing-only准备并优先完成可复用/空卡候选；API执行仍遵守总四并发，不打断标签任务。最终接收仍依赖修订后核查，不能因不在标签队列就自动接受。

## 2026-11-17 已完成修订快照合并及完整测试通过

- overlay_completed_20261117T1144Z成功合并已完成173/15/201标签和888人物工具，不含运行中的627队列。覆盖5837库存，2802暂定标签、1142未解决、1893历史复用，编译候选4367源图/7336题。不是最终接收数量。
- 输入/监督/观察7336题ID集合及唯一性一致，模型输入无顶层semantic_answer。缺真实工具观察342道人物题：194缺观察，148新题/题目变化；不能复用旧题工具。后续待最终标签稳定后去重补齐，当前API并发保持不变。
- 完整unittest 444项通过（115.214秒），日志/tmp/full_annotation_unittest_20261117T1144Z.log；快照alignment_audit.json保存整数核验。修订后视觉核查、工具验收及最终发布未完成。

## 2026-11-17 修复生成题既有来源绑定

- 唯一冲突题ext_59c9127f61fc912b2d03来自275项repair_v2的annotation.json，其哈希0ac045d5bf32b630a8cc7d17cb109f8bcba745fc0422f0f766f2684954b0fe5c已由旧batch02—18视觉记录保存；201项队列及新标签与该问题完全相同，并非本轮改题。
- assemble_full_repair仅在库存/原标签问题均空时允许使用已经bound读取并保留哈希的前序修订问题；原题优先、无来源或不同题仍拒绝。新增来源链回归测试，相关10项测试通过。历史冻结API runner及输入未修改，后台任务不受影响。
- 下一步重新生成已完成覆盖层快照并核验缺工具清单；本轮代码仍未完成全阶段测试/最终交付。源基点c20d5ad。

## 2026-11-17 已完成修订合并发现1项问题来源冲突

- 尝试合并173/15/201已完成标签及888人物工具时，身份检查正确停止，无快照发布。逐项定位唯一冲突ext_59c9127f61fc912b2d03：原库存和原标签问题为空，201项队列与新标签使用同一生成题。需追溯生成题来源并显式绑定后适配，不能跳过校验。诊断保存在repair_v2/overlay_merge_diagnostic_20261117T1141Z.json。
- 旧pipeline_full.publish仅绑定原始run并重新编译旧标签，不可直接用于修订发布；须新增独立发布入口保留最终标签/审核/工具来源。后台627任务未重启，旧资产未修改。

## 2026-11-17 后续409项及1项生成题运行准备完成

- 409项已通过冻结runner prepare，独立目录`artifacts/runs/20261117T113726Z_pengxingchen-91_assistant_review_retry_v4`，尚未API执行。
- 唯一缺原题项ext_e838eeb287e3ae69e8da为既有API生成人物题，原样保留已生成问题、单列generated1_retry队列，不供旧答案；来源标签和图像哈希核对通过。prepare目录`artifacts/runs/20261117T113800Z_pengxingchen-91_generated_question_retry_v2`，尚未执行，不混入原题成绩。
- 接续顺序：当前627完成及审计 → 已准备33生成题 → 409原题 → 1生成题；总并发不超过4。全部结果仍需最终复核和统一发布。

## 2026-11-17 扩查后续盲核队列冻结

- batch149—189共549条实际视觉复核记录，去重冻结409项独立API盲核输入；26项已在既有冻结队列，113项保留非重试处置，1项缺原题单列。全部409输入图像哈希核对通过，输入只含原图/原题/选项及公共元数据，不含旧答案、审核说明或几何。
- 队列位于assistant_review_v1/batch149_189_retry_*；尚未启动。先完成现有627项，再接续已准备33项和本409项，总API并发不超过4。原题无效和证据不足不靠重复调用强行接收。
- 当前已触发扩查覆盖核对通过：1830不同原图、198固定样本，人物/动物扩查组成员均已实际查看；修订后核查、工具验收、最终发布仍未完成。源基点57e4197。

## 2026-11-17 动物93组扩查完成

- batch189新增17张实际查看，累计1830不同原图、198/198固定样本；动物93组18/18完成。记录侧别解释、肢体连接及坐标尺度问题，3项列独立盲核候选；黑牛前后肢目标错误、猎豹/leopard原题错误及类别前提疑点单列；新增哈希、唯一计数和整组覆盖通过。
- 当前已触发的人物/动物整组扩查全部完成；627项API进程3357890现场存活，后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物90组扩查完成

- batch188新增19张实际查看，累计1813不同原图、198/198固定样本；动物90组20/20完成。记录侧别解释、肢体连接及坐标尺度问题，3项列独立盲核候选；腊肠犬抬爪标签反转，低清豹/马保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物剩余1组扩查；627项API进程3357890现场存活，后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物89组扩查完成

- batch187新增19张实际查看，累计1794不同原图、198/198固定样本；动物89组20/20完成。记录侧别解释、肢体连接及坐标尺度问题，4项列独立盲核候选；长颈鹿/deer原题错误、物种前提疑点及多抬蹄歧义单列；新增哈希、唯一计数和整组覆盖通过。
- 动物剩余2组扩查；627项API进程3357890现场存活，后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物88组扩查完成

- batch186新增19张实际查看，累计1775不同原图、198/198固定样本；动物88组20/20完成。记录侧别解释、肢体连接及坐标尺度问题，3项列独立盲核候选；低清黑马及围栏遮挡鸡腿保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物剩余3组扩查；627项API进程3357890现场存活，后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物86组扩查完成

- batch185新增19张实际查看，累计1756不同原图、198/198固定样本；动物86组20/20完成。记录侧别解释、肢体连接及坐标尺度问题，2项列独立盲核候选；原题主体指代及后腿交叠需复核；新增哈希、唯一计数和整组覆盖通过。
- 动物剩余4组扩查；627项API进程3357890现场存活，后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物83组扩查完成

- batch184新增19张实际查看，累计1737不同原图、198/198固定样本；动物83组20/20完成。记录侧别解释、肢体连接及坐标尺度问题，4项列独立盲核候选，低清马蹄及犬眼保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物剩余5组扩查；627项API进程3357890现场存活，后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物82组扩查完成

- batch183新增19张实际查看，累计1718不同原图、198/198固定样本；动物82组20/20完成。记录前后肢目标混淆、侧别/坐标问题，4项列盲核候选，低清羊及草遮水牛保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物6组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物80组扩查完成

- batch182新增19张实际查看，累计1699不同原图、198/198固定样本；动物80组20/20完成。记录坐标、侧别、猩猩物种/主体问题，4项列盲核候选，裁切鸡脚保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物7组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物79组扩查完成

- batch181新增19张实际查看，累计1680不同原图、198/198固定样本；动物79组20/20完成。记录坐标、肢体身份、物种/主体歧义，5项列盲核候选，3项草遮保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物8组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物77组扩查完成

- batch180新增19张实际查看，累计1661不同原图、198/198固定样本；动物77组20/20完成。记录坐标尺度、侧别/远近冲突及deer/长颈鹿原题错误，1项列盲核候选；新增哈希、唯一计数和整组覆盖通过。
- 动物9组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物76组扩查完成

- batch179新增19张实际查看，累计1642不同原图、198/198固定样本；动物76组20/20完成。记录远近肢体、坐标及物种疑点，4项列盲核候选，绘画马/草遮牛保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物10组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物75组扩查完成

- batch178新增19张实际查看，累计1623不同原图、198/198固定样本；动物75组20/20完成。记录坐标尺度、肢体连接及yak/野牛原题冲突，4项列盲核候选；新增哈希、唯一计数和整组覆盖通过。
- 动物11组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物74组扩查完成

- batch177新增19张实际查看，累计1604不同原图、198/198固定样本；动物74组20/20完成。记录几何、北极熊侧别、猩猩物种前提及象/马身份冲突，5项列盲核候选；新增哈希、唯一计数和整组覆盖通过。
- 动物12组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物73组扩查完成

- batch176新增19张实际查看，累计1585不同原图、198/198固定样本；动物73组20/20完成。记录几何尺度、马/小象目标与身份疑点，4项列盲核候选，裁切鸡爪保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物13组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 动物70组扩查完成

- batch175新增19张实际查看，累计1566不同原图、198/198固定样本；动物70组20/20完成。记录几何、猫前肢连接与翻身豹侧别疑点，7项列盲核候选，白牛遮挡保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物14组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点57e4197。

## 2026-11-17 batch149—174记录核对与交接

- 本批266条新增记录，累计1547不同原图；唯一性、198冻结样本覆盖、已完成扩查组覆盖及助手来源标志核对通过。人物11及动物67—69扩查完成，动物剩余15组。
- 201项完成审计及627项启动记录随本次保存；627项进程3357890在pengxingchen-91现场存活，tmux full-review-retry-v3-20261117T1050，最近56/627（45暂定、11未解决），无记录错误。运行源码/输入未改动，不停止后台任务。
- 当前分支research/visual-agent-rl-v1-20261024，源基点4310c30；无训练。修订、工具最终验收、发布及阶段完整unittest仍未完成；本次仅核查记录与文档，不重复历史完整测试。两份无关实验console日志保留未提交。下一步继续剩余扩查并按实施计划接续627/33及修订合并。

## 2026-11-17 动物69组扩查完成

- batch174新增19张实际查看，累计1547不同原图、198/198固定样本；动物69组20/20完成。记录几何及侧别推断错误，4项列盲核候选，2项遮挡/逆光保留未解决；新增哈希、唯一计数和整组覆盖通过。
- 动物15组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点4310c30。

## 2026-11-17 动物68组扩查完成

- batch173新增19张实际查看，累计1528不同原图、198/198固定样本；动物68组20/20完成。记录坐标尺度、侧别解释冲突及deer/长颈鹿原题错误，3项列独立盲核候选。新增哈希、唯一计数、整组覆盖通过；不是最终接收。
- 动物16组扩查、后台627项及后续33项、新增修订、工具最终验收和发布未完成。源基点4310c30。

## 2026-11-17 动物67组扩查完成

- batch172新增19张实际查看，累计1509不同原图、198/198固定样本；动物67组20/20完成。记录坐标尺度混用、牛/狮/象/马侧别疑点及多马主体歧义，6项列独立盲核候选。新增图像/标签哈希、唯一计数和整组覆盖通过；不是最终接收。
- 动物17组扩查、后台627项及后续33项、新增问题修订、工具最终验收和发布仍未完成。源基点4310c30。

## 2026-11-17 人物11组扩查完成

- batch171新增10张实际查看，累计1490不同原图、198/198固定样本；人物11组20/20完成。记录海豚托脚、脸部点和冲浪脚框几何问题及复杂姿态侧别疑点，3项列独立盲核候选。新增图像/标签哈希、唯一计数通过；不等同最终接收。
- 后台627项API仍运行；动物18组扩查、后续33项及新增修订、工具最终验收和发布未完成。源基点4310c30。

## 2026-11-17 人物11组扩查继续

- batch170新增9张实际查看，累计1480不同原图、198/198固定样本，人物11组10/20。记录滑冰脚框/锚点问题，2项列盲核候选，标签相容项仍不当最终接收；新增哈希和唯一计数通过。
- 627项后台、后续33项及新增修订、整组扩查、工具最终验收和发布未完成。源基点4310c30。

## 2026-11-17 全部198固定样本已实际检查

- batch169检查人物11/61组已完成的173项修订产物，累计1471不同原图、198/198固定样本；核对全部冻结sample id覆盖，不再受旧pending字段阻塞。女子抬脚修订标签本次相容；计算器/遥控器原题冲突及手部描述问题触发人物11组扩查。原/修订标签与图像哈希绑定保留。
- 固定抽查完成不等于验收完成：动物已触发扩查及人物11组、API627/33项及新增修订、工具最终验收和发布仍未完成。源基点4310c30。

## 2026-11-17 动物固定抽查全部完成

- batch168新增10张实际查看，累计1469不同原图、196/198固定样本；动物93组固定样本已全查，86/88/89/90/93问题列扩查，剩余人物11/61组固定样本待修订后检查。发现原题猪实际犬、交叉猫前腿身份冲突等，新增哈希与唯一计数通过。
- 627项后台PID3357890确认存活，12/627（11暂定、1未解决），无记录错误。后续33项、整组扩查、修订合并、工具验收与发布未完成。源基点4310c30。

## 2026-11-17 动物74—83固定抽查完成

- batch167新增10张实际查看，累计1459不同原图、186/198固定样本；74/75/76/77/79/80/82/83目标、身份或几何问题列扩查，剩余12固定样本。新记录哈希及唯一计数通过。
- 627项后台修订、后续33项、整组扩查、工具最终验收与发布未完成。新增问题不改写冻结队列。源基点4310c30。

## 2026-11-17 动物66—73固定抽查完成

- batch166新增8张实际查看，累计1449不同原图、176/198固定样本；67/68/69/70/73几何问题触发扩查，剩余22固定样本。母幼犀牛歧义及低清牛保持未解决；新记录哈希与唯一计数通过。
- 627项API后台修订、后续33项、扩查、工具最终验收与发布未完成。新增问题不改写冻结队列。源基点4310c30。

## 2026-11-17 201项完成、627项后台接续

- 201项独立盲核已完成：160暂定、41未解决；原PID3347032确认退出，全部队列/源码/计划/图像哈希、标签身份与计数核验通过，completion audit保存逐项标签哈希。仍待视觉最终验收。
- 627项启动前源码/计划/队列/图片哈希通过，在tmux full-review-retry-v3-20261117T1050启动；PID3357890现场存活、四并发、无新增GPU。运行目录artifacts/runs/20261117T102400Z_pengxingchen-91_assistant_review_retry_v3。33既有生成题保持准备状态，待627项完成后接续。
- 当前实际视觉检查1441图、168/198固定样本；剩余30固定抽查、后续新增问题去重修订、工具最终验收和全量发布未完成。源基点4310c30。

## 2026-11-17 动物64组扩查完成

- batch165新增10张实际查看，累计1441不同原图、168/198固定样本；64组20/20完成，当前已触发扩查收齐，剩余30固定样本。保存犬落地前腿身份冲突及几何问题，3项列盲核候选；新增哈希及唯一计数通过。
- 后台201项进程3347032确认存活，197/201（157暂定、40未解决），无记录错误；后续627/33项、剩余抽查、修订合并、工具验收与发布未完成。源基点4310c30。

## 2026-11-17 动物64组扩查继续

- batch164新增9张实际查看，累计1431不同原图、168/198固定样本，64组10/20。保存狼/斑马身份与几何疑点，2例猫头鹰列盲核候选，遮挡低清马保持未解决；新增哈希和唯一计数通过。
- 后台201项进程3347032确认存活，193/201（155暂定、38未解决），无记录错误；后续627/33项、剩余抽查、修订合并、工具验收与发布未完成。源基点4310c30。

## 2026-11-17 动物61组扩查完成

- batch163新增10张实际查看，累计1422不同原图、168/198固定样本；61组20/20完成，64待扩查。发现象前后肢混淆，保存几何及遮挡问题；新增图片/标签哈希及唯一计数通过。
- 后台及后续API修订、剩余抽查、工具最终验收与发布未完成，新增问题不改写冻结队列。源基点4310c30。

## 2026-11-17 动物61组扩查继续

- batch162新增9张实际查看，累计1412不同原图、168/198固定样本，61组10/20；保存马落地/抬起描述冲突及几何问题，2项列盲核候选；新记录哈希与唯一计数通过。
- 后台201项进程3347032确认存活，183/201（146暂定、37未解决），无记录错误。后续627/33项、剩余抽查、修订合并、工具验收和发布未完成。源基点4310c30。

## 2026-11-17 动物58组扩查完成

- batch161新增10张实际查看，累计1403不同原图、168/198固定样本；58组20/20完成，61/64待扩查。发现犬竖耳描述/答案与图相反，保存几何及遮挡问题；新记录哈希和唯一计数通过。
- 后台及后续API修订、剩余抽查、工具最终验收和发布未完成，新增问题不改写冻结队列。源基点4310c30。

## 2026-11-17 动物58组扩查继续

- batch160新增9张实际查看，累计1393不同原图、168/198固定样本，58组10/20。记录虎目标、犀牛身份及坐标尺度问题；3例猫眼标签本次一致但非最终接收。新记录哈希与唯一计数通过。
- 后台201项进程3347032确认存活，173/201（139暂定、34未解决），无记录错误；后续627/33项、剩余抽查、修订合并、工具验收与发布未完成。源基点4310c30。

## 2026-11-17 动物58—65固定抽查完成

- batch159新增8张实际查看，累计1384不同原图、168/198固定样本；58/61/64几何问题触发扩查，剩余30固定样本。低清豹/牛/鸡保持未解决，犬睁眼题列盲核候选。新增哈希与唯一计数通过。
- 后台及后续API修订、扩查、工具最终验收与发布未完成，新增问题不改写冻结队列。源基点4310c30。

## 2026-11-17 动物57组扩查完成

- batch158新增10张实际查看，累计1376不同原图、160/198固定样本；57组20/20完成，当前已触发扩查收齐，剩余38固定样本。保存坐标问题与犀牛身份疑点，低清/绘画马保持未解决；新增哈希和唯一计数通过。
- 后台201项进程3347032确认存活，164/201（131暂定、33未解决），无记录错误。后续627/33项、剩余抽查、修订合并、工具最终验收和发布未完成。源基点4310c30。

## 2026-11-17 动物57组扩查继续

- batch157新增9张实际查看，累计1366不同原图、160/198固定样本，57组10/20；保存隐藏眼侧别疑点、蜷卧犬目标错误及坐标问题；新记录哈希和唯一计数通过。
- 后台及后续API修订、剩余抽查、工具最终验收与发布未完成，不改写冻结队列。源基点4310c30。

## 2026-11-17 动物54组扩查完成

- batch156新增10张实际查看，累计1357不同原图、160/198固定样本；54组20/20完成，57待扩查。记录母幼斑马主体歧义、犀牛抬腿身份错误及坐标尺度问题；新记录哈希与唯一计数通过。
- 后续API修订、剩余抽查、工具最终验收和发布未完成，不将检查当最终接收。源基点4310c30。

## 2026-11-17 动物54组扩查继续

- batch155新增9张实际查看，累计1347不同原图、160/198固定样本，54组10/20；记录物种前提、北极熊身份及马/狼坐标问题，3项列盲核候选，黑马保持未解决。新记录哈希与唯一计数通过。
- 后台201项进程3347032确认存活，155/201（127暂定、28未解决），无记录错误；后续627/33项、剩余抽查、修订合并、工具验收与发布未完成。源基点4310c30。

## 2026-11-17 动物53组扩查完成

- batch154新增10张实际查看，累计1338不同原图、160/198固定样本；53组20/20完成，54/57待扩查。记录白马目标错误、坐标尺度及缺眼/闭眼前提疑点；新增图片和标签哈希、唯一计数通过。
- 后台201项进程3347032确认存活，147/201（120暂定、27未解决），无记录错误。后续627/33项、剩余抽查、修订合并、工具验收和发布未完成。源基点4310c30。

## 2026-11-17 动物53组扩查继续

- batch153新增9张实际查看，累计1328不同原图、160/198固定样本；53组10/20。保存象目标错位及链脚侧别疑点、猪/犬/羚羊几何问题；豹单眼与羊耳标列盲核候选。新记录哈希与唯一计数通过。
- 后台及后续API修订、剩余抽查、工具最终验收和发布未完成，新增问题不改写冻结队列。源基点4310c30。

## 2026-11-17 动物52组扩查完成

- batch152新增11张实际查看，累计1319不同原图、160/198固定样本；52组20/20完成，53/54/57待扩查。保存物种前提错误/疑点与坐标错位，裁切猪蹄保持未解决；新增哈希及唯一计数通过。
- 后台201项进程3347032现场存活，139/201（114暂定、25未解决），无记录错误。后续627及33项待启动，修订/剩余抽查/工具最终验收/发布未完成。源基点4310c30。

## 2026-11-17 动物52组扩查继续

- batch151新增8张实际查看，累计1308不同原图、160/198固定样本，52组9/20。保存交叉犬前腿身份疑点、坐标尺度问题，长颈鹿/犀牛列盲核候选；两例闭眼题本次标签相容但不等同最终接收。新增哈希与唯一计数通过。
- 后台及后续API修订、剩余抽查、工具最终验收、发布未完成；新增问题不改写冻结627项队列。源基点4310c30。

## 2026-11-17 动物51组扩查完成

- batch150新增13张实际查看，累计1300不同原图、160/198固定样本；51组20/20完成，52/53/54/57待扩查。保存牛/大猫目标错误、坐标问题，6张原题列盲核候选；新记录哈希及唯一计数通过。
- 后台201项进程3347032确认存活，130/201（107暂定、23未解决），无记录错误。后续627及33项尚未启动，修订/剩余抽查/工具最终验收/发布未完成。源基点4310c30。

## 2026-11-17 动物51组扩查继续

- batch149新增6张实际查看，累计1287不同原图、160/198固定样本，51组7/20；保存熊猫后腿连接与旧答案冲突、象/猫坐标问题及牛侧别疑点，犬睁眼原题列盲核候选。新记录哈希和唯一计数通过。
- batch149及后续新增问题不改写已冻结627项队列，后续另行去重；后台201项、其后627及33项修订、扩查、工具最终验收与发布仍未完成。源基点4310c30。

## 2026-11-17 33项既有生成题来源恢复

- 缺原始问题的33项均存在旧API生成题，已逐项读取题目、验证标签来源哈希和原图可读性，单列generated33_retry队列。输入仅既有问题/原图，无旧答案或审核几何，不计原题基准，不新造题。
- prepare完成：artifacts/runs/20261117T102650Z_pengxingchen-91_generated_question_retry_v1；未启动API，等待201项结束后顺序运行627项及33项，保持四并发。新队列与原627冻结队列分离。
- 剩余固定抽查38项及已触发五组扩查、标签修订、工具最终验收和发布仍未完成。

## 2026-11-17 后续627项盲核队列已冻结

- batch19—148共927条视觉检查记录：627项新盲核候选，51项已有队列排除，216项保留既有处置，33项缺原始问题单独保留。仅原图/原题/原选项进入API，不传旧答案或审核几何；627图片哈希及可读性通过。
- prepare成功，未发API请求：artifacts/runs/20261117T102400Z_pengxingchen-91_assistant_review_retry_v3；配置绑定源码、模型、队列及计划。需待201项任务真实结束并核验后再启动，保证总四并发。
- 201项进程3347032现场存活，108/201（86暂定、22未解决），无记录错误。后续任务：完成该队列核验→启动627项→继续剩余固定/整组抽查→修订合并与工具验收→发布；33项需核查新生成题来源，不能编造原题。仍未最终接收或训练。

## 2026-11-17 动物50—57固定抽查完成

- batch148新增8张真实查看，累计1281不同原图、160/198固定样本；51/52/53/54/57目标或几何问题触发整组扩查，剩余38固定样本。马、牛列盲核候选；草遮羚羊保持未解决。新增图片/标签哈希与唯一计数通过。
- API修订、扩查、工具最终验收与全量发布仍未完成，不把检查当接收。

## 2026-11-17 动物49组扩查完成

- batch147新增13张实际查看，累计1273不同原图、152/198固定样本；49组20/20完成，目前已触发扩查收齐，剩余46固定样本。保存牛/熊目标错误、坐标尺度问题，7张明确目标原题列独立盲核候选；新增哈希及唯一计数通过。
- 后续API修订、剩余抽查、工具最终验收和发布未完成，不将检查当接收。

## 2026-11-17 动物49组扩查继续

- batch146新增6张实际查看，累计1260不同原图、152/198固定样本；49组7/20。记录象目标框错位、马/长颈鹿坐标尺度问题及雪豹遮挡身份疑点，耳标羊列独立盲核候选。新增哈希与唯一计数通过。
- 现场确认201项API进程3347032存活，86项完成（69暂定、17未解决），无记录错误；后续修订、工具最终验收及发布未完成。

## 2026-11-17 动物48组扩查完成

- batch145新增7张实际查看，累计1254不同原图、152/198固定样本；48组20/20完成，49待扩查。保存像素/归一化坐标混用、犬肢体身份疑点；低清遮挡豹保持未解决。新增图片与标签哈希、唯一计数通过。
- 后台201项独立盲核、后续修订、工具最终验收与发布仍未完成；不是最终接收。源基点51ab66f。

## 2026-11-17 动物48组扩查继续

- batch142—144新增12张，累计1247不同原图、152/198固定样本；48组13/20、49待扩查。保留白马遮挡未解决、兔缺失眼否定及空框，记录羚羊/虎几何问题；新记录哈希与唯一计数通过。
- 201项后台盲核、后续修订、工具最终验收和发布未完成。源基点51ab66f。

## 2026-11-17 动物47组扩查完成

- batch138—141完成47组20/20实际查看，累计1235不同原图、152/198固定样本；48/49待扩查、剩余46固定样本。记录犬抬爪答案反向、几何问题及非侧别原题，保留独立盲核候选；新记录哈希与唯一计数通过。
- 201项后台盲核、后续标签修订、工具最终验收及发布未完成，不将检查当最终接收。源基点51ab66f。

## 2026-11-17 动物47组扩查继续

- batch138—140新增12张，累计1228不同原图、152/198固定样本；47组13/20、48/49待扩查。保留缺失眼否定与空框，记录辅助点坐标、幼鹿身份问题及盲核候选。新记录哈希及唯一计数通过。
- 201项后台盲核、后续修订、工具最终验收及发布未完成。源基点51ab66f。

## 2026-11-17 动物46组扩查完成

- batch134—137完成46组20/20实际查看，累计1216不同原图、152/198固定样本；47—49待扩查、剩余46固定样本。保留多主体歧义、人遮后腿身份不确定及几何问题；新记录哈希及唯一计数通过。
- 201项后台盲核、后续修订、工具最终验收与发布未完成，不将检查当接收。源基点51ab66f。

## 2026-11-17 动物46组扩查继续

- batch134—136新增12张，累计1209不同原图、152/198固定样本；46组13/20、47—49待扩查。保存几何偏位及独立盲核候选，新增记录哈希与唯一计数通过。
- 201项后台盲核、后续标签修订、工具最终验收及发布未完成，不将检查当接收。源基点51ab66f。

## 2026-11-17 动物46—49固定抽查完成

- batch133新增4张，累计1197不同原图、152/198固定样本；46—49标签/几何问题列整组扩查，剩余46固定样本。保留物种前提及左右身份疑点，不以API一致代替视觉核验；新记录哈希与唯一计数通过。
- 201项后台盲核、后续修订、工具最终验收及发布未完成。源基点51ab66f。

## 2026-11-17 动物44组扩查完成

- batch129—132完成44组20/20实际查看，累计1193不同原图、148/198固定样本；已触发扩查当前收齐，剩余50固定样本。保存侧倾闭眼、肢体连接和几何疑点，新增记录哈希及唯一计数通过，不等同最终接收。
- 201项后台盲核、后续修订、工具验收与全量发布未完成。源基点51ab66f。

## 2026-11-17 动物44组扩查继续

- batch129—131新增12张，累计1186不同原图、148/198固定样本；44组13/20。保留草遮挡未解决，记录犀牛身份、马几何问题和盲核候选。新记录哈希与唯一计数通过。
- 201项后台盲核、后续修订、工具最终验收及发布未完成。源基点51ab66f。

## 2026-11-17 动物42组扩查完成

- batch125—128完成42组20/20实际查看，累计1174不同原图、148/198固定样本；44仍待扩查，剩余50固定样本。保存坐标错位和肢体身份疑点；新记录哈希与唯一计数通过，不等于标签修订或最终接收。
- 201项后台独立盲核、后续修订、工具最终验收和发布未完成。源基点51ab66f。

## 2026-11-17 15项修订完成、201项接续

- 15项独立盲核完成：13暂定、2未解决，旧PID3346021退出；源码/队列/图片哈希及逐项身份与计数核对通过。201项冻结公共题队列经同样预检后在tmux full-review-retry-v2-20261117T0952启动，PID3347032现场存活，四并发，无新增GPU。
- batch125—127新增12张真实查看，累计1167不同原图、148/198固定样本，42组13/20、44待扩查。新增记录哈希及唯一计数通过。后续去重修订、剩余抽查、工具最终验收与发布未完成。源基点51ab66f，host pengxingchen-91。

## 2026-11-17 动物42—45固定抽查完成

- batch124新增4张，累计1155不同原图、148/198固定样本；42/44几何错误触发整组扩查，剩余50固定样本。倒挂猴原题手/足条件不符保持未解决，白犬列盲核候选。新记录哈希及唯一计数通过。
- 15项后台修订、201项后续队列、工具验收和发布未完成；不把检查当最终接收。源基点9fcf567。

## 2026-11-17 动物40组扩查完成

- batch120—123完成40组20/20实际查看，累计1151不同原图、144/198固定样本；目前已触发扩查收齐，剩余54固定样本。保留框偏位、身份疑点和原题错误，不伪造接收。新记录哈希及唯一计数通过。
- 173项盲核已完成（151暂定、22未解决），旧进程退出，队列/源码/图片哈希及记录身份核验通过；15项修订在tmux full-review-retry-20261117T0946启动，PID3346021现场存活。201项后续队列、工具最终验收及发布未完成。源基点9fcf567。

## 2026-11-17 动物40组扩查继续

- batch120—122新增12张，累计1144不同原图、144/198固定样本；40组13/20，剩余54固定样本。保留抬爪语义、海豹/犬坐标错误和雪豹落地状态疑点。新记录哈希及唯一计数通过。
- 后台PID3333705现场存活，173项已161项（140暂定、21未解决）；后续标签修订、工具验收和发布仍未完成。源基点9fcf567。

## 2026-11-17 动物39组扩查完成

- batch116—119完成39组20/20实际查看，累计1132不同原图、144/198固定样本；40待扩查、剩余54固定样本。保存坐标、身份、原题物种疑点，隐藏足端不伪造几何；新记录哈希与唯一计数通过。
- 后台盲核、后续标签修订、工具验收与最终发布仍未完成，未将检查当最终接收。源基点9fcf567。

## 2026-11-17 动物39组扩查继续

- batch116—118新增12张，累计1125不同原图、144/198固定样本；39组13/20、40待扩查。保留绘画来源、腿连接疑点、坐标偏位及前景马单眼盲核候选。新增记录哈希与唯一计数通过。
- 后台PID3333705现场存活，173项已138项（121暂定、17未解决）；后续修订、工具最终验收与发布仍未完成；未将检查记为最终接收。源基点9fcf567。

## 2026-11-17 动物38组扩查完成

- batch112—115完成38组20/20实际查看，累计1113不同原图、144/198固定样本；39/40仍待扩查，剩余54固定样本。保存坐标错位、交叉肢体身份和原题物种疑点，未将检查当标签修订或最终接收。新增记录哈希及唯一计数通过。
- 后台独立盲核及后续修订、工具最终验收和全量发布仍未完成。源基点9fcf567，host pengxingchen-91。

## 2026-11-17 动物38组扩查继续

- batch112—114新增12张实际查看，累计1106不同原图、144/198固定样本；38组13/20，39/40仍待扩查。黑马身份理由及猫眼框列修订候选，两张未解决图列独立盲核候选。记录哈希、唯一计数通过，不等于最终接收。
- 后台PID3333705现场存活，173项已118项（104暂定、14未解决）。后续API队列、最终工具验收及发布未完成。源基点9fcf567。

## 2026-11-17 动物38—41固定抽查完成

- batch111新增4张，累计1094不同原图、144/198固定样本；38/39/40目标框偏位触发整组扩查，剩余54固定样本。新增记录图片/标签哈希及唯一计数通过。
- 美洲鸵隐藏眼问题列独立盲核候选，保留否定和空目标框，不改写原题。173项后台盲核继续，后续队列、标签修订、工具最终验收和发布未完成。源基点9fcf567，host pengxingchen-91。

## 2026-11-17 动物36组扩查完成

- batch107—110完成36组20/20实际查看，累计1090不同原图、140/198固定样本；当前已触发扩查收齐，剩余58固定样本。新增记录哈希与唯一计数通过。
- 保留主体限定和隐藏眼空框，草遮挡前蹄未解决；可恢复题仅列独立盲核候选，不用审核答案补标签。173项后台盲核、15/201及后续队列、工具验收和发布未完成。源基点0a09a70，host pengxingchen-91。

## 2026-11-17 动物36组扩查继续

- batch107—109新增12张，累计1083不同原图、140/198固定样本；36组13/20已查，剩余58固定样本。保留猫身份理由疑点、狼框偏位及野牛原题物种问题，骑乘马列盲核候选。
- 新记录图片/标签哈希及唯一计数通过；PID3333705现场存活，173项已73项（65暂定、8未解决），不新增并发API。最终修订、工具验收及发布未完成。源基点0a09a70。

## 2026-11-17 动物34组扩查完成

- batch103—106完成34组20/20实际查看，累计1071不同原图、140/198固定样本；36组待扩查，剩余58固定样本。新增记录图片/标签哈希与唯一计数通过。
- 保留后足出界/草遮挡未解决，记录象交叉后腿身份及鸡题目标解释疑点；独立盲核候选不输入审核答案，检查不是标签修订或最终接收。173项后台及后续队列、工具验收与发布未完成。源基点0a09a70，host pengxingchen-91。

## 2026-11-17 动物34组扩查继续

- batch103—105新增12张，累计1064不同原图、140/198固定样本；34组13/20已查，36组待扩查，剩余58固定样本。两张低可辨识样本保留未解决，沙滩犬后腿列盲核候选，另一犬标签可见一致。
- 新记录哈希与唯一计数通过；不新增API/GPU队列，不把检查当修订或验收。173项后台盲核及后续队列、工具验收与全量发布仍待完成。源基点0a09a70。

## 2026-11-17 动物34—37固定抽查完成

- batch102新增4张，累计1052不同原图、140/198固定样本；34/36因目标框偏位或耳框范围错误列扩查，剩余58固定样本。原图/标签哈希及唯一计数通过。
- 熊前爪、猫睁眼列盲核候选，保持原题和真实来源；后台PID3333705现场存活，173项已59项（52暂定、7未解决）。不增加并发API任务，最终修订/工具验收/发布未完成。源基点0a09a70。

## 2026-11-17 动物33组扩查完成

- batch98—101完成33组20/20实际查看，累计1048不同原图、136/198固定样本；已触发整组扩查当前收齐，剩余62固定样本。新增记录图片/标签哈希和唯一计数通过。
- 记录前后肢误判、象前腿目标错选及物种前提疑点；保留原题、来源与遮挡未解决，不把检查意见发给API当答案。173项后台盲核继续；15/201队列及后续发现去重盲核、最终工具验收/发布未完成。源基点0a09a70，host pengxingchen-91。

## 2026-11-17 动物33组扩查继续

- batch98—100新增12张，累计1041不同原图、136/198固定样本；33组13/20已查，剩余62固定样本。保留插画来源、运动模糊未解决及多羊主体限定，侧别疑点待独立盲核。
- 新记录哈希及唯一计数通过；后台PID3333705现场存活，173项已49项（43暂定、6未解决），后续队列未启动。最终标签修订、工具验收及发布未完成。源基点0a09a70。

## 2026-11-17 动物32组扩查完成

- batch94—97完成32组20/20实际查看，累计1029不同原图、136/198固定样本；33组待扩查，剩余62固定样本。新增记录图片/标签哈希和唯一计数通过。
- 记录可见目标误标隐藏、鸡背面视角错误、猫前后肢疑点；保留遮挡和草覆盖条件，检查不等同修订或接收。173项后台独立盲核继续，15/201队列及后续发现待执行；最终工具验收及发布未完成。源基点0a09a70，host pengxingchen-91。

## 2026-11-17 动物32组扩查继续

- batch94—96新增12张，累计1022不同原图、136/198固定样本；32组13/20已查，33待扩查，剩余62固定样本。三张可见标签一致，箭毒蛙原题单眼前提待核。
- 新记录图片/标签哈希及唯一计数通过，保留助手来源，不代表最终接收；173项后台盲核继续，后续标签修订、工具验收和全量发布未完成。源基点0a09a70。

## 2026-11-17 动物30组扩查完成

- batch90—93完成30组20/20实际查看，累计1010不同原图、136/198固定样本；32/33组待扩查，剩余62固定样本。新增记录哈希和唯一计数通过。
- 记录错误遮挡状态、眼侧别错误、肢体连接疑点及坐标错位；保留可恢复候选及证据不足，不将检查当标签修订或最终接收。173项后台盲核继续，后续队列及全量发布尚未完成。源基点0a09a70，host pengxingchen-91。

## 2026-11-17 动物30组扩查继续

- batch90—92新增12张，累计1003不同原图、136/198固定样本；30组13/20已查，32/33待扩查，剩余62固定样本。猴后脚实际可见但旧标签称隐藏，另有框偏位及肢体连接疑点，记录待盲核。
- 新记录图片/标签哈希与唯一计数通过；不修改冻结runner、不新增API/GPU队列。后台173项盲核继续，最终修订、工具验收和发布未完成。源基点0a09a70。

## 2026-11-17 动物30—33固定抽查完成

- batch89新增4张，累计991不同原图、136/198固定样本；30、32、33组因目标连接/证据不足/猫正背视角解释错误列整组扩查，剩余62固定样本。记录哈希和唯一计数通过。
- 羚羊抬蹄列独立盲核候选；不以检查意见直接补答案。后台PID3333705现场存活，173项盲核已22项（21暂定、1未解决），无新增API任务。最终修订及验收未完成。

## 2026-11-17 动物26—29固定抽查完成

- batch88新增4张，累计987不同原图、132/198固定样本，剩余66固定样本。两题可见标签一致，象前腿列盲核候选，远景狼侧别不足保留未解决；本批无新增整组扩查。
- 新记录图片/标签哈希及唯一计数通过；未新增API/GPU调用，173项后台独立标签核查继续。后续修订、工具最终验收及发布未完成，源基点0a09a70。

## 2026-11-17 动物25组扩查完成

- batch84—87完成25组20/20实际查看，累计983不同原图、128/198固定样本；已触发整组扩查当前收齐，剩余70固定样本。新增记录哈希及唯一计数核验通过。
- 草遮挡羊蹄、象后腿歧义保留待解决；可恢复原题进入后续去重盲核，审核意见不作为API答案提示。未将检查等同修订或验收。
- 173项后台标签盲核继续，15/201项队列及后续发现仍待执行；最终工具验收和全量发布未完成。源基点0a09a70，host pengxingchen-91。

## 2026-11-17 动物25组扩查继续

- batch84—86新增12张，累计976不同原图、128/198固定样本；25组13/20已查。发现双耳标签/原题物种疑点、后腿目标歧义及像素框混用问题，保留独立盲核；不强行接收。
- 新记录哈希及唯一计数核验通过。173项后台PID3333705现场存活，11项完成（10暂定、1未解决）；15/201队列尚未启动。最终修订、工具验收与发布未完成。

## 2026-11-17 动物24组扩查完成

- batch82—83新增11张实际视觉核查，24组20/20完成；累计964不同原图、128/198固定样本。剩余25组扩查及70固定样本。新增记录图片/标签哈希与唯一计数核验通过。
- 发现目标框偏移、原题物种描述与身份推理疑点；虎/猫隐藏眼原题保留否定，不绘制隐藏几何。未解决项保留，检查不是修订或最终接收。
- 173项API标签盲核在独立tmux继续；15/201队列待顺序运行，后续发现仍需去重盲核。最终发布未完成，未启动训练。源基点0a09a70，host pengxingchen-91。

## 2026-11-17 人物工具结束，173项独立标签盲核已启动

- 人物工具full_status complete，888/888完成：808通过、80回退；原PID3307351已退出。888项输入身份、原图哈希、成功PNG哈希及渲染审核、失败回退原图已独立复核通过，尚未最终视觉验收。
- 173项冻结坐标标签队列已在tmux full-coordinate-20261117T0842启动，PID3333705，4并发；run为artifacts/runs/20261117T050049Z_pengxingchen-91_full_coordinate_verification_v1。初始状态running，实际进程已核验；旧答案不进入盲核。15及201项仍待顺序执行，禁止并发启动。
- 助手检查957不同原图，128/198固定样本；24组余7张、25组余19张，70固定样本待查。标签修订、工具最终验收与全量发布未完成；不启动训练。

## 2026-11-17 动物24组扩查继续

- batch80—81新增8张，累计953不同原图、128/198固定样本；24组已查9/20，25组待扩查，剩余70固定样本。两张视觉标签一致，两张肢体身份待盲核；检查不代表最终接收。
- 人物工具PID3307351现场存活，876/888完成（796通过、80回退），未启动竞争API队列。389项准备队列仍待工具结束后执行。新增记录哈希与唯一计数通过，最终修订及发布未完成。

## 2026-11-17 动物22—25固定抽查完成

- batch79实际查看4张，累计945不同原图、128/198固定样本；24、25组目标框偏位触发整组扩查。马单眼列入盲核候选，扬尘遮挡保留未解决。
- 新记录哈希与唯一性核验通过；不新增API/GPU调用、不将检查当最终接收。剩余70固定样本、两组扩查及标签修订/工具验收/发布未完成。源基点4815cc6，host pengxingchen-91。

## 2026-11-17 动物21组扩查完成

- batch75—78完成动物21组剩余19张，20/20实际查看；累计941不同原图、124/198固定样本，仍有74固定样本待查。新增记录哈希与唯一计数核验通过。
- 记录肢体身份、坐标偏位及原题物种描述疑点；遮挡证据不足保留未解决。检查不是标签修订或最终接收，未将检查答案发送API。
- 未修改冻结runner、未新增API/GPU调用。389项准备队列及后续发现去重盲核、工具最终验收和全量发布仍待完成。源基点4815cc6，host pengxingchen-91。

## 2026-11-17 动物20组整组扩查完成

- batch70—74完成剩余19张，20组20/20实际查看；累计922不同原图、124/198固定样本。新增图片/标签SHA和唯一计数已核验；待扩查21，另74固定样本。
- 记录马眼侧别错误、羚羊目标框错位、后肢身份疑点及可恢复原题；遮挡不足保留未解决，不输入检查答案给API。
- 未修改冻结runner、无新增API/GPU。人物工具后台继续；389项准备队列待其结束后顺序执行。batch19以后新发现需去重盲核，最终修订、工具验收与发布未完成。源基点e27da55，host pengxingchen-91。

## 2026-11-17 动物19组扩查及固定抽样续接

- batch65完成动物18—21四个固定样本，19—21触发扩查；batch66—69完成19组其余19张。累计903不同原图、124/198固定样本；新增图片/标签SHA和唯一计数核验通过。待扩查20、21，另74固定样本。
- 记录猫眼/鸟眼侧别错误、前后肢身份与目标框疑点、远景遮挡及可恢复原题；不把检查判断提供为API答案提示，不强行接收隐藏几何。
- 未修改冻结runner，无新增API/GPU。人物工具后台继续；389项准备队列等待其结束后顺序运行。batch19以后新增发现仍需去重盲核，最终修订、工具验收与发布未完成。源基点6cf5b5a，host pengxingchen-91。

## 2026-11-17 动物15组扩查及固定抽样续接

- batch60完成动物5、15—17四个固定样本；15触发扩查，batch61—64完成其余19张。累计880不同原图、120/198固定样本；新增图片/标签SHA与唯一计数已核验。当前已触发组扩查收齐，剩余78固定样本。
- 记录象前肢错为后肢、犬后腿身份疑点、几何偏位及可恢复原题；所有检查保持助手来源和evidence_verified=false。新发现需去重盲核，不能把检查意见当API答案输入。
- 未修改冻结runner，无新增API/GPU。人物工具后台继续；389项准备队列等待其结束再顺序执行，最终标签修订、工具验收及发布未完成。源基点03376f6，host pengxingchen-91。

## 2026-11-17 人物104组扩查及最后固定抽样续接

- batch55完成103—105组3个固定样本；104框偏位触发扩查，batch56—59完成其余19张。累计857不同原图、116/198固定样本，新记录图片/标签SHA及唯一计数已核验。当前已触发整组扩查收齐；剩余80动物固定样本及2个人物待修订固定样本。
- 记录多处几何偏位、持物手/主体歧义及原题花滑与草地图不符；不按惯用手填答案，不换主体凑接收，新生成题来源保留。检查完成不代表标签修订或最终验收。
- 未修改冻结runner，无新增API/GPU。人物工具后台继续；389项准备队列等待其结束后顺序运行，batch19以后新发现仍需去重有限盲核。源基点16874c4，host pengxingchen-91；最终发布未完成。

## 2026-11-17 人物101组整组扩查完成

- batch51—54完成剩余19张，人物101组20/20实际查看；累计835不同原图、113/198固定样本。新增图片/标签SHA和唯一计数已核验；当前已触发整组扩查收齐，另85固定样本未完成。
- 记录花滑直腿目标错选为弯腿、千分框偏位及可恢复原题；单板行进方向不足保留未解决。新生成题、历史照片来源保持，不把检查判断作为API答案提示。
- 未修改冻结runner，无新增API/GPU；人物工具后台继续。389项已准备队列等待其结束后顺序执行，batch19后新发现仍需去重安排盲核。最终修订、工具验收与发布未完成。源基点7044bc1，host pengxingchen-91。

## 2026-11-17 动物14组整组扩查完成

- batch47—50完成剩余19张，动物14组20/20已实际查看；累计816不同原图、113/198固定样本。新增图片/标签SHA和唯一计数已核验；当前待扩查人物101，另85固定样本。
- 记录多例近侧/解剖左右混淆、可见目标错误置空、几何偏位及抬爪多解疑点；未解决样本的可恢复候选需独立盲核，不输入检查答案提示，遮挡不足不强行接收。
- 未修改冻结runner、无新增API/GPU。人物工具仍执行；389项既有队列等待其结束后顺序运行。最终标签修订、工具验收与发布未完成。源基点911c551，host pengxingchen-91。

## 2026-11-17 动物13组整组扩查完成

- batch43—46完成剩余19张，动物13组20/20已实际查看；累计797不同原图、113/198固定样本。新增记录图片/标签SHA与唯一计数已核验；待扩查动物14、人物101，另85固定样本。
- 记录近侧与解剖左右解释错误、前后腿身份疑点及坐标偏位。隐藏蹄保留未解决；API重核不能读取本次判断作为答案提示。检查完成不是标签已修正或最终接收。
- 无新增API/GPU、未修改冻结runner。人物工具后台继续；389项准备队列等待该任务结束后顺序运行。后续仍需新发现去重盲核、剩余抽样、工具验收与最终发布。源基点a5e2b01，host pengxingchen-91。

## 2026-11-17 人物101—102固定抽样完成

- batch42新增2张，累计778不同原图、113/198固定样本；图片/标签哈希与唯一计数已核验。人物101目标框偏位触发整组扩查，102保留API独立盲核候选。待扩查：动物13、14，人物101；剩余85固定样本。
- 已按冻结required_reviews减实际已查ID生成remaining_fixed_samples，防止重复抽样计数。389项队列继续等待人物工具结束；现场PID3307351存活，515/888（471通过、44回退）。
- 本轮不修改冻结源码，不新增API/GPU调用。检查不是修订或最终接收；后续继续抽样、扩查、有限盲核与统一发布。源基点b8caf61，host pengxingchen-91。

## 2026-11-17 动物固定抽样续接及重复计数修复

- batch41查看4张，其中动物11组已在batch03检查，重复记录单独保存、不重复计数。实际新增3张，累计776不同原图，111/198固定样本；动物13、14组需整组扩查。发现马蹄框偏位及豹近侧/解剖侧别解释错误；未修订为接收标签。
- 389项后续盲核队列的输入/源码/计划哈希及互斥已核验，等待人物工具任务完成再顺序启动，无新增API调用。最终标注、工具与发布验收尚未完成。

## 2026-11-17 第99组扩查完成，累计773张实际原图

- batch40新增19张，累计773不同原图、108/198固定样本；新增原图/标签SHA和唯一性核验通过。当前已触发组扩查完成，另90固定样本待检查，修订及最终验收未完成。
- 记录睁眼侧别反向、近地膝盖解释不符、多处框偏位；双眼近闭合和持物手遮挡不强行给答案。新发现后续去重173/15/201队列盲核，不输入本次答案判断。
- 人物全量PID3307351本轮现场存活，检查474/888（436通过、38回退）；无新增API/GPU，未改冻结源码、不训练。源基点f98def7，host pengxingchen-91；继续剩余固定样本、有限修订、工具验收和最终发布。


## 2026-11-17 第95组扩查完成，累计754张实际原图

- batch39新增19张，累计754不同原图、108/198固定样本；新增原图/标签SHA及总唯一性核验通过，旧批次复用未变验证。当前待扩查99，另90固定样本未完成。
- 记录持披萨手错连肩膀、触控板手侧别解释待核、多处坐标偏位；不由侧脸或惯用动作直接判手侧别。可见持物手/耳部未解决题后续与173/15/201队列去重盲核，不把本次判读当API输入答案。
- 人物全量PID3307351现场存活，检查424/888（389通过、35回退）；本轮无新增API/GPU、未改冻结源码、不训练。源基点67a574b，host pengxingchen-91；继续剩余扩查/固定抽样，标签修订、工具质量验收与最终发布未完成。


## 2026-11-17 第94组扩查完成，累计735张实际原图

- batch38新增19张，累计735不同原图、108/198固定样本；新增原图/标签SHA及总唯一性核验通过，旧批次复用未变验证。待扩查95、99，另90固定样本未完成。
- 记录新娘持花束被解释为持烟花、纯小提琴范围外图、多处框偏位；持香蕉手不能以拍照习惯/戴表惯例定侧别。否定持拍题保留not条件，隐藏手与双脚离冰不强造可见目标。新发现后续去重173/15/201盲核队列，未计修复成功。
- 人物全量PID3307351现场存活，检查401/888（367通过、34回退）；本轮无新增API/GPU、未改冻结源码、不训练。源基点2a99fa3，host pengxingchen-91；继续剩余扩查/固定抽样，标签修订、工具质量验收和最终发布未完成。


## 2026-11-17 第93组扩查完成，累计716张实际原图

- batch37新增19张，累计716不同原图、108/198固定样本；新增原图/标签SHA及总唯一性核验通过，旧批次复用未变验证。待扩查94、95、99，另90固定样本未完成。
- 记录双手抱玩偶的单手答案歧义、可见右耳错标left、多处框偏位及插兜手/睁眼证据待核；不靠惯用动作填答案，不补隐藏几何。后续发现与173/15/201队列去重盲核，检查不算修复成功。
- 人物全量PID3307351现场存活，检查378/888（347通过、31回退）；本轮无新增API/GPU、未改冻结源码、不训练。源基点116586c，host pengxingchen-91。继续其余扩查/固定抽样，标签修订、工具质量验收与最终发布未完成。


## 2026-11-17 第92组扩查完成，累计697张实际原图

- batch36新增19张，累计697不同原图、108/198固定样本；新增原图/标签SHA及总唯一性通过，未变旧批次复用验证。待扩查93、94、95、99，另90固定样本未完成。
- 记录skater原题与水球原图不符、隐藏踏板脚证据不足、多处千分框偏位；不以另一脚抬起证明踩踏板，不补隐藏几何。可见手部未解决题留作去重盲核候选，不发旧答案或本次判断给API。
- 人物全量PID3307351现场存活，检查359/888（330通过、29回退）；本轮无新增API/GPU、未改冻结源码、不训练。源基点d6adb50，host pengxingchen-91。继续其余扩查/固定抽样，与173/15/201队列去重修订，最终工具验收及发布未完成。


## 2026-11-17 第91组扩查完成，累计678张实际原图

- batch35新增19张，累计678不同原图、108/198固定样本；新增原图/标签SHA和总唯一性核验通过，未变旧批次复用验证。待扩查92、93、94、95、99，另90固定样本未完成。
- 原题花滑主体与跨栏原图不符、双眼眯起的单眼睁开证据不足、多处框偏位已分别记录；不改原题主体或强选目标。历史动作图/绘画保留来源；可恢复未解决原题后续去重173/15/201队列盲核，未计修复完成。
- 人物全量PID3307351现场存活，检查335/888（307通过、28回退）；本轮无新增API/GPU、未改冻结源码、不训练。源基点0da7787，host pengxingchen-91。下一继续扩查及固定抽样，标签修订、工具质量验收及发布未完成。


## 2026-11-17 第90组扩查完成，累计659张实际原图

- batch34新增19张，累计659不同原图、108/198固定样本；新增原图/标签SHA及总唯一性通过，旧批次复用未变验证。待扩查91、92、93、94、95、99，另90固定样本未完成。
- 记录闭眼侧别反向、持手机手错连肩膀、多处框偏位及纯弓具范围外图；不强制给器物图造身体题。持拍/持板等可恢复原题进入待盲核发现，后续去重173/15/201队列，不将本次判读作为API答案。
- 人物全量PID3307351现场存活，检查316/888（290通过、26回退）；本轮无新增API/GPU，未改冻结源码，不训练。源基点b887002，host pengxingchen-91；继续其余扩查、固定抽样与修订，工具验收及最终发布未完成。


## 2026-11-17 第89组扩查完成，累计640张实际原图

- batch33新增19张，累计640不同原图、108/198固定样本。新增原图/标签SHA和总唯一性通过，旧批次复用未变验证；待扩查90、91、92、93、94、95、99，另90固定样本未完成。
- 记录两例可见右耳错标left、击球者平放脚被当抬跟脚、多处框偏位；持琴颈等可恢复原题列入待盲核发现，不按惯用动作填答案。新增发现后续去重173/15/201队列，检查不是修复结果。
- 人物全量PID3307351现场存活，检查296/888（270通过、26回退）；本轮无新增API/GPU、未改冻结源码、不训练。源基点ddf1fd0，host pengxingchen-91；继续其余扩查/固定抽样，完整修订、工具验收与发布尚未完成。


## 2026-11-17 第87组扩查完成，累计621张实际原图

- batch32新增19张，累计621不同原图、108/198固定样本；新增原图/标签SHA及总唯一性通过，未变旧批次复用验证。待扩查89、90、91、92、93、94、95、99，另90固定样本尚未完成。
- 发现背对镜头左右关系被理由写反、多处目标框偏位及可见性待核；不直接反转答案，持球手连接需独立盲核。旗帜/设备遮挡处保持空框，不猜隐藏几何。新增发现后续去重173/15/201冻结队列处理，检查不等于修复。
- 人物全量PID3307351现场存活，检查273/888（250通过、23回退）；本轮无新增API/GPU、未改冻结源码，不训练。源基点279339a，host pengxingchen-91。继续其余扩查与固定抽样，最终标签修订、工具验收和统一发布未完成。


## 2026-11-17 第86组扩查完成，累计602张实际原图

- batch31新增19张，累计602不同原图、108/198固定样本。新增原图/标签SHA及总唯一性通过，旧批次复用未变验证；待扩查87、89、90、91、92、93、94、95、99，另90固定样本尚待完成。
- 记录坐标偏位、持刀手以戴表惯例推断侧别的问题；惯用侧/戴表习惯不作为独立证据。隐藏持板手/插兜手保留空框，绘画保留来源类型。待修项后续去重173/15/201队列盲核，未计修复成功。
- 人物全量PID3307351现场存活，检查251/888（229通过、22回退）；本轮无新增API/GPU、未改冻结源码、不训练。源基点b099050，host pengxingchen-91。继续扩查与剩余抽样，最终标签修订、工具验收和发布尚未完成。


## 2026-11-17 第84组扩查完成，累计583张实际原图

- batch30新增19张，累计583不同原图、108/198固定样本。新增原图/标签SHA及总唯一性通过，旧批次沿用已验证绑定；待扩查86、87、89、90、91、92、93、94、95、99。
- 记录多处像素/千分坐标偏位、接地脚原题前提疑点和镜面自拍左右证据不足；可读水印不能证明未镜像，不直接反转答案。远景冲浪/射箭保留未解决。后续发现与173/15/201队列去重盲核，检查不替代修订结果。
- 人物全量PID3307351现场存活，检查228/888（207通过、21回退）；本轮无新API/GPU，未改冻结源码，不训练。源基点a43cfa4，host pengxingchen-91。继续其余扩查及90固定样本，完整标签/工具验收和发布未完成。


## 2026-11-17 第82组扩查完成，累计564张实际原图

- batch29新增19张，累计564不同原图、108/198固定样本。新增原图/标签SHA和总唯一性核验通过，未变旧批次复用验证。尚待扩查84、86、87、89、90、91、92、93、94、95、99；修订及最终验收未完成。
- 记录千分框偏位、隐藏持棒手侧别待核和接冰脚范围疑点。空框不因目标隐藏而强行补齐；绘画/印刷图保留来源类型。新发现后续去重173/15/201队列，盲核不输入旧答案或本次判读。
- 人物全量PID3307351现场存活，检查205/888（184通过、21回退）。本轮无新API/GPU、未改冻结源码，不训练。源基点a6bdba7，host pengxingchen-91；继续其余扩查及剩余90固定样本，随后统一修订、工具验收和发布。


## 2026-11-17 第81组扩查完成，累计545张实际原图

- batch28新增19张，累计545不同原图、108/198固定样本。新增原图/标签SHA及总唯一性通过，旧批次沿用未变验证；其余12个已触发组仍待扩查。
- 新记录睁眼侧别错误、目标框偏位、左侧男子主体歧义和接地脚原题预设疑点；不将较低脚当接地脚，不选择更容易主体。待修项后续与173/15/201队列去重盲核，不发本次答案判断。
- 人物全量PID3307351现场存活，检查180/888（160通过、20回退）；本轮无新API/GPU或源码修改。最终修订、工具质量检查及发布未完成，不训练。源基点bc7a982，host pengxingchen-91；下一继续扩查及剩余90固定样本。


## 2026-11-17 固定样本108/198，累计526张实际原图

- batch27检查人物81—100组20个固定样本，累计526不同原图、108/198固定样本；新增原图/标签SHA和总唯一性核验通过，旧批次沿用未变绑定。
- 原题foot持牌被API擅自解释为hand、闭眼侧别错误及多处像素/千分框偏位触发整组扩查：81、82、84、86、87、89、90、91、92、93、94、95、99，尚未扩查/修订。远景、遮挡和原题预设不成立仍保留未解决，不强造答案。
- 人物全量PID3307351现场存活，检查163/888（145通过、18回退）；本轮无新增API/GPU，未改冻结源码。新增发现后续与173/15/201冻结队列去重，不把检查意见发成API答案提示。下一扩查错误组、继续剩余90固定样本，再完成修订、工具核验与发布；未启动训练。源基点2076570，host pengxingchen-91。


## 2026-11-17 第79组扩查完成，累计506张实际原图

- batch26新增19张，累计506不同原图、88/198固定样本。新增原图/标签SHA及全部记录唯一性核验通过；旧批次复用未变绑定。当前已触发的整组原图扩查已完成，但修订、剩余110个固定样本及工具/最终验收尚未完成。
- 两例可见右耳与left标签不符，多例千分框偏位；双脚腾空的单脚题保留歧义，不挑一脚强答。检查记录不替代修订结果，不作为API答案提示。新增发现后续与173/15/201队列去重处理。
- 人物全量PID3307351现场存活，检查时140/888（124通过、16回退）；原动物任务已结束，不重启。本轮无新增API/GPU，未改冻结源码，不训练。源基点6508552，host pengxingchen-91。下一继续其余固定样本及有限盲核，最终汇总修订和工具资产发布。


## 2026-11-17 第77组扩查完成，累计487张实际原图

- batch25新增19张，累计487不同原图、88/198固定样本。新增原图/标签SHA和总唯一性核验通过；未变旧批次复用既有验证。待扩查79，最终标签修订、工具质量验收及发布仍未完成。
- 陶器无人物/动物单列范围外；若干候选框实际采用像素量级而协议要求千分坐标，记录几何重核；水下手臂保留未解决，不画隐藏目标。可恢复原题进入待去重盲核发现，不发送本次判断作为API答案提示。
- 人物全量PID3307351现场存活，最新检查115/888（103通过、12回退）；动物1124已完成不重启。本轮无新增API/GPU、未改冻结源码。下一继续79及剩余固定样本，并与173/15/201队列去重修订。源基点5fc686d，host pengxingchen-91；未启动训练。


## 2026-11-17 第72组扩查完成，累计468张实际原图

- batch24新增19张，本轮两组共38张；累计468不同原图、88/198固定样本。新增图片/标签SHA检查及总唯一性通过，未变旧批次沿用已有验证。待扩查77、79，标签修订和最终验收未完成。
- 新记录双手均搭吉他造成单手题歧义、spoon与餐叉的原题疑点、多处坐标偏位；无原题远景体育馆不强生成简单题。旧答案、API一致或检查记录均不当独立真值。
- 本轮无新增API/GPU、无冻结源码修改；人物全量PID3307351现场存活，原动物任务已完成，不重启。后续继续剩余固定样本/错误组，再与173/15/201队列去重修订、核验工具和发布。源基点01eabd3，host pengxingchen-91。


## 2026-11-17 第70组扩查完成，累计449张实际原图

- batch23新增19张，累计449不同原图、88/198固定样本。新增图片/标签SHA核验通过，未变旧批次复用已验证绑定；总记录唯一性核对通过。待扩查72、77、79，仍无最终接收。
- 记录手套/眼/手目标框偏位，以及极度后弯、剪影、单一腾空脚不明确等疑点。新增发现后续与173/15/201冻结队列去重，不覆盖既有记录或强填答案。
- 人物888全量PID3307351现场存活，初查30完成（24通过/6回退），实时以full_status为准；动物已完成并审计，不重启。上轮远端01eabd36ffa170e1a2cc573886945a85437ac34f已核验。本轮无新增API/GPU、无源码修改。源基点01eabd3，host pengxingchen-91。


## 2026-11-17 14:32 动物1124补偿完成，人物888全量已启动

- 动物run `20261117T035005Z_pengxingchen-91_full_repair_v2`完整1124/1124，1063通过API工具审核、61原图回退，原PID3285425已退出。逐项结果/成功图片SHA、原图回退、冻结代码队列及审核字段独立核对通过，见repair_v2/animal_completion_audit.json及animal_completed_results.jsonl；这不是最终视觉质量验收。
- 61失败：30审核拒绝/不确定、10缺coordinate_space、7API错误、14几何断言失败。保留全部失败，不自动改成功或再开无限补偿。
- 人物调度PID3289817已结束4题smoke，2成功/2失败。Codex实际看原图与提议叠图：前后脚错选被审核拒绝、遮挡耳根据耳饰推测框被几何拒绝；另两题定位基本一致。失败回退有效，无代码修正；human_smoke_review.json保存实际检查和哈希，不宣称全量质量通过。
- 冻结888题全量现于tmux `full-human-tools-20261117T0631`运行，host pengxingchen-91，PID3307351，run=`20261117T043343Z_pengxingchen-91_full_human_tool_repair_v1/api_v1`，入口run_full_human_tool_repairs.py run --scope full；4小批结果含失败直接复用，总4 API并发、不占GPU。真实进程/命令已核验，human_full_launch.json绑定配置/启动脚本/审核身份。日志full_console.log，实时full_status.json。
- 下一：继续固定抽样/扩查；人物全量结束后核验，按顺序运行173坐标盲核、15首批复核、201新增盲核，后续发现再去重冻结。再补变化题工具、合并最终处置和发布。全库存标注未完成，原始run不覆盖，不训练。本轮未改冻结源码。


## 2026-11-17 第68组扩查完成，累计430张实际原图

- batch22新增19张，累计430不同原图、88/198固定样本；全部图片/标签SHA核验通过。待扩查70、72、77、79，尚未最终接收。
- 新发现闭眼侧别反向、原题滑板主体不存在及多处目标框错位；袖章证据不足、出画演奏者手侧别等保留待核，不能按常识补标签。未来重核继续去重173/15/201已冻结队列。
- 上轮远端4350c77574d692e5b260100550cd6f5572fce4cb已核验。本轮无新增API/GPU、无源码修改。动物补偿和人物接续进程现场存活，完整标注任务未完成，不训练。源基点4350c77，host pengxingchen-91。


## 2026-11-17 第65组扩查完成，累计411张实际原图

- batch21新增19张，本轮两组共38张；累计411原图、88/198固定样本，图片/标签SHA全部核验通过。尚待扩查68、70、72、77、79，检查仍不等于接收。
- 新发现两例可见右耳错标left、多处坐标错位；两眼均部分睁开等歧义保留未解决，不强迫单一答案。新发现后续与173/15/201队列去重，尚未执行的修订不计已修复。
- 本轮无新增API/GPU或源码修改，后台原动物与人物接续任务继续。完整标注阶段未完成，不训练。源基点b1ceb32，host pengxingchen-91。


## 2026-11-17 第64组扩查完成，累计392张实际原图

- batch20新增19张，累计392不同原图、88/198固定样本；全部图片/标签SHA验证通过。待扩查65、68、70、72、77、79，仍无最终接收。
- 记录多例坐标错位、原题skater/figure skater身份限定待核、耳框/手框范围疑点。被马遮挡的右手保持空框，未假造隐藏几何。新发现后续必须与173/15/201冻结队列去重，不改已冻结快照。
- 上轮远端b1ceb328c1aa783e82f548a7c4971f895ef43b6a已核验；动物修复和人物调度现场存活。本轮无新增API/GPU或源码修改。源基点b1ceb32，host pengxingchen-91；最终数据验收仍未完成，不训练。


## 2026-11-17 第62组扩查完成，累计373张实际原图

- batch19补查第62组其余19张，累计373不同原图、88/198固定样本，全部图片/标签SHA核验通过。尚待扩查64、65、68、70、72、77、79。
- 新发现陶器非目标图、目标框错位及手表题框到肘部；两张插兜手保持不可见空框，不伪造几何。问题记录进入open_findings，未来重核须与已冻结173/15/201队列去重，不能改写201冻结快照。
- 上轮远端7e935b84b17c7af871cb47b35a842640c915fa01已核验。后台动物及人物调度现场存活，本轮无新增API/GPU、无冻结源码修改，完整标注任务未完成。源基点7e935b8，host pengxingchen-91。


## 2026-11-17 固定样本88/198，累计354张原图

- 已将本轮之前全部真实检查发现去重为201项新盲核队列，排除35项（已有队列/原题有效性处置/无已冻结问题等），不含旧答案/审核提示。prepare成功，0 API请求；run=`artifacts/runs/20261117T061633Z_pengxingchen-91_assistant_review_retry_v2`，入口verify_full_coordinate_labels.py。必须在现有动物、人物、173及15项队列之后执行，保持总4并发。冻结公共队列、发现快照、排除处置及计划在assistant_review_v1/batch02_18_retry_*，retry_v2_launch绑定配置哈希。准备不等于已修复，未来发现需与该201队列再次去重。

- batch18完成第62—80组19个固定样本；第61组已有标签修复排队，未计本轮已查。累计354不同原图、88/198固定样本，全部图片/标签SHA验证通过。
- 框错位与原题类别不符触发组62、64、65、68、70、72、77、79扩查，尚未完成。原题未来动作条件不改成当前前脚；绘画保留来源类型，不冒充照片。仍无最终接收。
- 本轮无新增API/GPU、无源码修改，后台动物及人物调度现场存活。上轮远端460f9e195a7ec7863e8780e673c54a4305100112已核验。后续集中去重已查发现，准备有限盲核；并继续固定样本与扩查。源基点460f9e1，host pengxingchen-91。


## 2026-11-17 第58组扩查完成，累计335张实际原图

- batch17新增19张，本轮两组合计38张；累计335不同原图、69/198固定样本。图片/标签SHA全量核验通过，当前已触发整组原图扩查均完成，但问题修订与工具复查仍未完成，不自动验收。
- 新记录绿色短裤主体不存在、耳框与饰物混淆、坐标错位、可见手臂被留空框以及镜面自拍侧别疑点。镜面仅为待核假设，未直接反转标签。原题主体不成立不改成更容易题目。
- 本轮无新增API/GPU或冻结源码修改。后续继续剩余129个固定样本、集中去重盲核及真实工具/最终发布验收。完整标注任务未完成，不训练。源基点463f399，host pengxingchen-91。


## 2026-11-17 第55组扩查完成，累计316张实际原图

- batch16新增19张，累计316不同原图、69/198固定样本；全部已查图片/标签SHA验证通过，待扩查组58。标签/几何待修订，不自动接收。
- 新记录右耳错标left、持牙刷侧别疑点、双手托蛋糕题意歧义、若干坐标错位与skater题干不符。无原题射箭图只可走新生成题流程，不能补造原题历史。
- 上轮远端463f399f08951cea218e66266efe4f798fd50c68已核验。本轮无新增API/GPU、无源码修改，后台动物补偿和人物调度现场存活。源基点463f399，host pengxingchen-91；继续组58、剩余固定抽样、集中盲核和工具发布验收，不训练。


## 2026-11-17 第53组扩查完成，累计297张实际原图

- batch15补查第53组19张，本轮合计新增38张，累计297原图、69/198固定样本；全部图片/标签SHA核验通过。尚待扩查55、58，仍需其余固定样本与修订后验收。
- 多处千分框错位、原题称skater而原图为水球运动员等问题已记录。区分原题有效性、几何错误和待核身体侧别，不静默改题或将机器一致当独立真值。open_findings持续去重汇总，未执行重核不算修复完成。
- 后台动物修复和人物接续调度仍正常，本轮无新增API/GPU或源码修改。最终数据阶段未完成，不训练。源基点0d8a3c4，host pengxingchen-91；上轮远端SHA已核实。


## 2026-11-17 第51组扩查完成，累计278张实际原图

- batch14检查第51组其余19张；累计278不同原图、69/198固定样本。所有记录图片/标签SHA验证通过。尚待扩查53、55、58；检查不等于修订后接收。
- 发现持滑板原题预设不成立（双手均未持板）、两只鞋都有黄色导致单脚问题不唯一，以及多处目标框错位。原题有效性问题与可修几何分别记录，不通过改题/选容易目标放行。
- 上轮全部待推送记录已正常push，并通过ls-remote核验远端0d8a3c4d91e68482ee223d62437f6c33edda2aec；历史SSH失败已恢复。后台动物修复与人物调度仍现场存活。本轮无API/GPU新任务、无源码修改，不训练。源基点0d8a3c4，host pengxingchen-91。


## 2026-11-17 第49组扩查完成，累计259张实际原图

- batch13检查第49组其余19张，本轮与batch12合计新增38张。累计259不同原图、69/198固定样本，图片/标签SHA全量核验通过。尚待扩查51、53、55、58，仍无最终组接收。
- 新发现坐标错位及原题sled与实际滑雪板不符；不静默改原题物件，不用运动员惯用手常识填远景答案。侧别/步态疑点保留待核，明确几何错误进入去重修订清单。
- 本轮无新增API/GPU，无源码修改；后台原任务继续，完整标注阶段未完成。GitHub此前22/443超时，本地/NAS保留；本轮源基点99363c6，host pengxingchen-91。后续继续错误组扩查、其余固定样本、API盲核及真实工具/发布验收。


## 2026-11-17 第47组扩查完成，累计240张实际原图

- batch12检查第47组剩余19张，累计240不同原图、69/198固定样本；所有记录图片/标签SHA验证通过。尚待整组扩查49、51、53、55、58，仍无最终组放行。
- 多例耳部/手部坐标错位、承托香蕉手臂框错目标、抬腿框偏位已记录；清晰可恢复原题列入盲核候选，主体歧义及极度后弯肢体侧别保留未解决。检查记录不替代修订后的验收，不发旧答案给API。
- 动物补偿与人物接续调度仍现场存活；本轮不新增API/GPU、不修改冻结源码、不训练。源基点99363c6，host pengxingchen-91。GitHub端口22/443此前均超时，NAS及本地提交保留，远端交付未完成。


## 2026-11-17 固定样本69/198，累计221张实际原图

- batch11检查人物46—60组15个固定样本，累计221张不同原图，所有已查图片/标签SHA核验通过。发现目标框错位/错目标的组47、49、51、53、55、58须整组扩查，尚未完成。未将可见性不足、侧别疑点和确定错误混为一类。
- 新发现包括托盘题框到披萨、戒指手题框到奖杯区域，以及多例疑似像素/千分坐标混用。否定持拍手题保持否定条件，隐藏托盆手不画猜测框。open_findings记录待修订处置，全部仍非最终接收。
- 后台动物修复与人物串行调度现场存活，未启动新增API/GPU或修改冻结源码。下一先扩查上述错误组，继续固定抽样及集中去重API盲核，最后完成工具/数据发布。源基点8775f1f，host pengxingchen-91；此前GitHub SSH超时，远程备份仍待核验。


## 2026-11-17 第43组扩查完成，累计206张实际原图

- batch10完成第43组剩余19张；累计206原图、54/198固定样本。全量已查记录的图片和标签SHA核验通过；当前已触发整组原图扩查均完成，修订和最终验收仍未完成。
- 本组发现多例像素/千分坐标错位及两例闭眼侧别错误，另有小提琴原图无人物/动物，应排除。明确问题进入open_findings，后续与173及15盲核队列去重，不将旧答案或审核结论发给初标API。技术问题和真实歧义分开，不重复跑已成功阶段。
- 本轮新增29张实际检查，无API/GPU新任务，无源码变动；最终标注阶段未完成。后台动物修复与人物串行调度继续。源基点c9135ae，host pengxingchen-91；后续剩余固定样本/有限盲核/工具与发布验收。


## 2026-11-17 固定样本54/198，累计187张原图核查

- batch09检查人物第36—45组10个固定样本，累计187不同原图，图片与标签SHA全量核验通过；0最终接收。第43组睁眼语义正确但几何坐标明显错位，触发整组扩查，尚未完成。
- 耳框与耳饰范围问题、极度后弯的肢体身份疑点分别记录，不把疑点当已证实错误。已有API候选正确不等于最终标签验收；剩余样本与错误组仍需推进。
- 动物修复和人物串行调度现场持续存活；本轮不新增API/GPU，不改冻结源码、不启动训练。检查记录已保存，后续集中去重重核队列，继续剩余抽查与真实工具验收。GitHub此前SSH超时，需正常推送并核实；本轮源基点c9135ae，host pengxingchen-91。


## 2026-11-17 人物第32组扩查完成，累计177张实际原图

- Git交接：检查记录已提交本地35ca41e；推送时GitHub SSH连接超时（exit128），当前GitHub备份未完成，NAS和本地提交保留。后续恢复网络后正常push并核验远端SHA，不重做视觉检查。

- batch08新增19张，第32组20张已实际查看；累计177不同原图，固定样本仍44/198。全部图片/标签SHA复核通过。当前已触发的整组原图检查完成，但问题修订、工具检查及最终组验收尚未完成，不自动接收。
- 新记录可见耳空框、耳框偏位、双盘题歧义及护腕/跨栏腿侧别疑点；明确错误和待核假设分别保存。低分辨率或方向不明的原题继续未解决，不强填监督答案。open_findings是待处置记录，不是修复结果。
- 后台动物修复及人物串行调度现场存活；本轮无新增API/GPU，无修改运行源码。后续继续剩余固定样本、集中去重盲核，再完成真实工具和最终发布。完整标注阶段仍未完成，不训练。源基点5f55063，host pengxingchen-91。


## 2026-11-17 人物第29组扩查完成，累计158张实际原图

- batch07检查第29组其余19张，整组20张原图已看；累计158不同原图、44/198固定样本。全部图片/标签SHA验证通过，0最终接收。已触发扩查中第32组仍待完成，其他固定样本继续按原队列。
- 新记录耳框单位/定位问题、持瓶手侧别待核，以及因远景/交叠无法确定的原未解决样本。可见耳与耳环饰物框严格区分；否定题不丢条件，不把未来迈步题换成当前最前脚。检查结果仅为修订/验收证据，旧标签和旧观察不覆盖。
- 旧SSH远端回读会话终态143；通过GitHub连接器fetch_commit按分支读取，确认远端bd72072158bb7db6e24092a8bd7fbdad3ac6c6a2与上轮本地相同，补足远程核验。API后台仍正常，无新增并发/GPU。后续Git网络查询设有限超时，远端SHA可用连接器核验，不无限等待。
- 本轮无源码或模型配置修改，只作实际视觉检查及哈希/远端核验。最终标注阶段未完成，不能训练。源基点bd72072，host pengxingchen-91。


## 2026-11-17 人物第18组扩查完成，累计139张实际原图

- batch06完成第18组其余19张；样本已在batch05检查，整组20张原图均已查看。累计139不同原图、44/198固定样本；人物第29/32组扩查仍待执行。记录SHA全量核验通过，accepted保持false。
- 新发现直腿题框到弯腿、冲浪板前后脚混淆、箱体被当作可见手、题问网球但目标物不明确等问题；明确错误与疑点分开。遮挡手且无配对几何的样本不因缺框强判失败，保留真实限制。open_findings为待修订/处置清单，不是已修复结果。
- 当前动物728/1124、690通过API审核/38回退，原进程及人物接续调度持续正常；未增API/GPU并发。历史publish依赖单一旧run及其annotation路径，最终必须使用已实现覆盖层汇总并适配发布，不能直接对旧run调用publish冒充修复交付。
- 本轮仅实际视觉记录/哈希核验和只读核查，源码未改；完整标注阶段仍未完成，不训练。源基点117cf45，host pengxingchen-91。下一继续剩余样本/扩查，待API结束核查小批并接续冻结任务。


## 2026-11-17 固定样本已核44/198，实际原图累计120

- batch05新增人物固定样本20张，累计120不同原图；44/198固定抽查样本已实际查看。所有已记录图片及标签SHA仍匹配，保持0最终接收。新发现组18睁眼侧别、组29击球手侧别/框、组32可见手被当隐藏目标，已明确列入待整组扩查[18,29,32]，尚未完成这三组，不放行。
- 原题多个主体/两只手同时持物/两臂均举起等情况单列歧义，不擅自挑更容易目标。尚待确认的侧别疑点与明确错误分开；问题记录汇入open_findings，非执行结果。已有173和15队列不重复请求，其余发现待集中冻结有限盲核。
- 本轮没有新增API/GPU或修改运行源码；后台动物修复、人物序列调度仍正常。下一先继续固定样本及已触发组扩查，动物结束后检查人物4题smoke再接续实际工具与盲核。全量数据仍未验收，不启动训练。源基点70aabdf，host pengxingchen-91。


## 2026-11-17 13:31 实际视觉检查累计100张，动物两组扩查完成

- 新检查动物固定样本10张，并完成错误触发的动物第1/8组各20张扩查；本轮扣重48张，累计100张不同原图。batch03/04逐张保存原图/标签SHA、原图或全画面1000像素缩略预览方法和实际判读。100条来源/哈希/未接收状态均核验通过，不是100张最终接受。
- 动物样本存在原题目标与框不符、像素/归一化混用、近远侧与解剖侧别混淆及主体/原题歧义。明确错误与尚待证实的侧别疑点分别记录；否定题的未显示眼保持空框，原题不能改成容易回答的新题。两个扩查组仍待问题修订/必要隔离与工具核查，不整组放行。
- 当前已完成逐图原图检查的错误组：人物6/10、动物1/8。open_findings继续汇总实际发现，不是已执行重核队列；后续集中去重已有173及15项任务，冻结剩余有限重核，修订后再检查。原始标签/工具均不覆盖，不将错标作为训练监督。
- 实查动物工具631/1124，598通过API审核/33回退，PID3285425及人物序列调度3289817仍活跃。没有新增API并发/GPU/训练。本轮仅视觉记录与哈希核验，源码未变，完整标注阶段仍未完成。


## 2026-11-17 13:23 实际视觉抽查累计52张，仍未最终验收

- 新查看固定样本10张，第10组插兜手左右错误触发整组20张扩查；扣重本轮29张，累计52张实际原图。batch02_labels记录逐张判断，两个批次全部图片/标签SHA复核通过，0接收、0伪造人工审核；partial_review_audit保存检查结果。工具未全部查看，不把标签检查冒充完整验收。
- 第10组进一步发现耳0047/15号抬腿侧别与几何错误，以及两张耳图的像素/归一化框偏位；已记录open_findings。茶炊图ext_cfcc461d4b9b74aec63a无人物，明确out_of_scope，不再请求API为其凑身体题。原错误标签不覆盖，当前预览全部仍accepted=false，发布前必须合并这些拒收/修订状态。
- 有些样本标签与原图相符，仍需所在组处理和工具核验；未知/遮挡/原题用词错误单列，不因API一致或不完整图像强填答案。后续继续剩余固定样本，集中冻结新错误的有限盲核队列，与已有173及15队列去重。
- 本轮仅实际检查记录和数据审计，源码/评分未改，未启动新增API/GPU。443完整测试已有通过；完整标注阶段交付时再做全套验收，当前不宣称完成。后台动物与人物串行调度继续，源基点a1cead6，host pengxingchen-91。


## 2026-11-17 13:19 首批真实视觉抽查发现语义/目标错误

- 固定人类组2/4/6/7的样本已实际看原图；组6投球手目标错误触发20张逐图扩查，合计23张（不重复计样本）。记录assistant_review_v1/batch01_labels.jsonl绑定实际图片和标签SHA，机器来源/evidence_verified=false，不是人工确认，不自动接受任何样本。
- 已发现：投球手semantic_answer=left但审核框和两题实际工具框到后撑脚；耳0180、耳环075、eye203、eye239有解剖左右反向，部分框也偏位；耳环087框偏向耳坠。说明独立API同意不等于正确，不能只凭工具通过率发布数据。相关原图/两张投球手实际工具图已查看；group6仍不能整组放行。
- 对有错误、可恢复或需确认的16项，1项已有173盲核队列，15项另冻结原题公共队列；原答案/人工分析不发给API。run=`artifacts/runs/20261117T051746Z_pengxingchen-91_assistant_review_retry_v1`，prepared_not_started；等当前动物/人物及173队列完成后，同verify_full_coordinate_labels入口有限重核，再对错误样本看修订结果。首轮准备缺本地id被拒绝，零API，原错误队列保留，补齐来源id后准备成功。
- 其余样本记录为标签视觉一致、无配对处置有依据或未解决保留，均不等同整组验收。人体目标不可见/肩点不全时不能伪造配对几何；原始样本处置仍保留。
- 最新动物521/1124，494通过API审核/27回退；原PID3285425与人物调度仍正常，未重复启动。全套443测试通过（assistant_review_v1/tests.log）。源基点0492007；本轮主要视觉记录与队列，无新代码/GPU/API请求。剩余固定组、已触发扩查的修订复核及工具检查仍须完成，不启动训练。


## 2026-11-17 13:13 后续修复合并入口实测完成

- assemble_full_repair新增可重复的--label-overlay与--human-tools：校验来源配置及冻结队列；标签必须保留原题/原选项/像素身份，工具必须逐字匹配问题和图片哈希；成功渲染文件再核哈希。不同覆盖层同ID冲突直接拒绝，不按有利结果选择。无--preview时拒绝未完成覆盖层。
- 真实全库存预览overlay_preview_20261117T0514Z覆盖5837图/7089题，保持4194候选源，236真实工具缺项；173盲核待处理状态准确保留。实际汇总审计overlay_preview_audit.json。人物/坐标API尚未执行，不冒充新结果；动物运行中读取逐项原子结果，因此此快照不是统一终态发布。
- 两项新增身份/改题拒绝测试通过，443完整unittest通过54.132秒（overlay_assembly_tests.log）。运行源码基点201f89d＋实际汇总SHA；未修改API运行代码、共享环境、旧产物，不消耗新API/GPU。后台动物与人物调度仍活跃。
- 后续按上一条进度接续：动物完成后人物smoke实际查看→888题→173项盲核→新题工具→重建此汇总→198组实际抽查/扩查及最终发布。当前仅汇总入口完成，全库存任务未完成。


## 2026-11-17 13:10 人物API串行调度与173项盲核准备

- 动物1124观察补偿PID3285425现场存活，最近398完成（377可用/21回退）；完整计数以同run/tools_status.json为准。没有新增并行API或GPU工作。
- tmux `full-human-api-sequence-20261117`、PID3289817在核对同机前序真实进程；前序完成且退出后自动执行4道人物smoke（2肢体/2头部），随后退出。当前waiting_for_active_predecessor、0新API调用。run为`artifacts/runs/20261117T043343Z_pengxingchen-91_full_human_tool_repair_v1/api_v1`。后台不会自动跳过实际小批检查启动888题。
- 下一会话查看四题实际渲染图和raw后，在tmux运行 `PYTHONPATH=src /root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python scripts/annotation/run_full_human_tool_repairs.py run --run artifacts/runs/20261117T043343Z_pengxingchen-91_full_human_tool_repair_v1 --scope full`；已有授权，不再要求人工审批。总API并发保持4，复用同身份smoke输出。
- 173项坐标冲突盲核已准备冻结队列、配置和源码：`artifacts/runs/20261117T050049Z_pengxingchen-91_full_coordinate_verification_v1`；尚未运行。人物完成后以 `verify_full_coordinate_labels.py run --out RUN`执行；两次独立新标注和最多一次语义复核，不读取旧答案/换算猜测，不复用旧标签请求。新产生工具缺项需继续补齐。
- 人物API配置在零请求前作revision2，原准备配置/源码保存在preexecution_revision；当前运行绑定不再改写。真实重复调度启动被CIFS文件锁拒绝（EACCES），原进程未变且无新增API；证据human_api_duplicate_probe.json。该行为不冒充正常完成。
- 最终441完整unittest通过40.359秒，日志followup_api_tests.log；源基点9feff8d及run源码哈希，当前提交另记Git。保留两个历史console无关变更。后续仍需合入人物/盲核结果、198组实际抽查/错误组扩查、最终数据发布；不启动训练，未验收完成。


## 2026-11-17 12:35 标签补偿完成，动物工具与人物候选并行

- 275标签正式结束：194候选、81未解决，原275均为旧未解决记录；不是最终接收。全库存原1893复用另计，新标注候选2623/未解决1321；其中4194源形成7089题，另322候选未编译为完整任务。198组实际抽查仍未完成。
- 原tmux full-repair-v2-20261117已自动切到tools，实际PID3285425，1124动物工具持续四并发API修复。标签阶段旧PID3277894已退出，不重启labels。动物实时计数看同run/tools_status.json。
- 冻结人物队列888题：132肢体缺项＋756头部失败/缺项。run=`artifacts/runs/20261117T043343Z_pengxingchen-91_full_human_tool_repair_v1`，tmux=full-human-candidates-20261117，PID3286138；启动前核查空卡，GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2，132/132候选生成完成，66次唯一实际计算；原始记录/问题/图片身份及contact sheet哈希逐条核对通过，进程已退出，GPU回到1MiB。真实DINO/RTMW，没有API调用或训练；候选生成不等于最终工具通过。
- 旧未解决中177例单位换算可解释几何分歧，4例已由本轮恢复，其余173已冻结公共问题队列及计划（coordinate_verification_queue/plan），API尚未启动；只是有界几何一致性假设，未自动更改任何旧标签。诊断/源码/候选记录均保留，后续不得用换算猜测当接受证据。
- 新代码及输入审计/诊断/候选准备相关测试通过；最终435完整unittest通过31.783秒。当前源基点1fef4d4＋实际run源码哈希，host pengxingchen-91；原API运行源码未改，两个历史console等无关变更保留。
- 下一：人物候选完整性已核验且GPU已释放；动物API队列完成后，依次用四并发API处理人物选择/头部实际观察、173单位冲突盲核及必要技术失败。再重建全库存并完成198组抽查/错误组扩查、隔离不可解样本、正式发布。所有原有范围和证据边界不变，不训练。


## 2026-11-17 12:14 输入隔离检查通过，等待标签补偿收口

- 同一后台labels PID3277894仍正常，最近171/275，116候选/55未解决；未重启或修改运行源码。先结束275标签，再由原tmux自动执行1124动物工具，当前不增加并行API请求。
- 6868题候选预览递归检查未发现答案/身份/审核框等监督字段混入输入；人物两题配对、动物原题/选项与答案映射核对通过。来源约束下3825题可列入训练资格预览、3043题应排除（含开发/评价/隔离来源），不把全库存都作为训练集。预览尚未最终接收，资格不等于训练授权。
- 3道人物题的主体描述包含解剖侧别措辞，均已生成待复核记录；涉及其他部位，不直接宣布答案泄漏或自动删题。最终抽查时核对是否必要及是否与图像相符。无额外API/GPU消耗。
- 新增输入审计入口及3针对性测试；431完整unittest通过28.751秒。结果artifacts/pipeline_full_v1/repair_v2/input_audit_v1，源基点47b591c，host pengxingchen-91。后续在标签阶段完成后重建预览/缺工具队列，继续人物工具修复与最终198组抽查，目标仍未完成。


## 2026-11-17 12:05 补偿继续运行，验收汇总入口已完成

- 已核验同一labels进程3277894及tmux持续正常，最近91/275，64候选/27未解决；动物1124工具阶段尚未开始，按原控制脚本随后自动执行。未重启、未增加API并发、未修改运行中的冻结源码。实时计数继续看原run状态。
- 新增assemble_full_repair只读汇总：合入166覆盖层及已完成修复；同question_id但问题或图片身份改变时拒绝旧观察复用；保留新题真实工具缺项。原历史V8的2600题嵌套/缓存回放schema核对为2494可用、106不可用，未重新生成或改写历史成果。
- 最新预览`artifacts/pipeline_full_v1/repair_v2/review_preview_v3_20261117T0404Z`覆盖5837库存；采样时原1893复用、2489新标签候选/1455未解决，共4066源形成6868题。50道人物新题缺工具（上肢24/下肢12/头部14），随后还可能增加。另头部旧观察652不可用，应在当前任务结束后沿明确像素协议修复；人物肢体保持V3路线。预览不是最终接收，不能直接启动训练。
- 保留198组核查计划和逐记录annotation/tool哈希。stable_sample_groups仅指当前补偿队列暂不改变，不是最终可免审标记。所有预览需在修复完成后重建，先补工具再冻结实际抽查。
- 新增入口7针对性测试及428完整unittest通过36.132秒；真实初次旧view_path格式错误保留并已修复。代码基点ac8dfdf，本轮仅CPU汇总/测试，无新API/GPU。详细紧凑结果assembly_preview_audit.json；全量预览与资源哈希留NAS，两个旧console改动保留。
- 下一：继续同一后台任务；labels完成后冻结新人物题缺项，复用匹配候选，空卡才生成必要肢体候选；当前API队列完成后修复头部失败及其他可确定问题，再进入198组实际抽查/扩查、正式发布。全库存目标仍未完成。


## 2026-11-17 11:52 全量定向修复已在tmux运行

- 已定位并处理三类可修复原因：API像素坐标被当归一化坐标；大图传输HTTP400（10.3/13.5MB两例压缩后均成功）；标注结构点schema及无序双点比较。新实现不改原图/旧run/旧答案，不猜测旧坐标单位。标签与工具新请求都明确发送图尺寸及像素单位，保留转换来源。
- 最终小批`20261117T034856Z_pengxingchen-91_full_repair_smoke_v3`：12工具中11可用/1回退，12实际叠图已检查（前10记录复用、2大图查看实际API传输图）；8标签5候选/3未解决，非最终接收。前两版功能失败及HTTP400原始记录保留。421完整unittest通过38.073秒；真实恢复所有item记录哈希不变、新API=0。
- 全量run=`artifacts/runs/20261117T035005Z_pengxingchen-91_full_repair_v2`，host=pengxingchen-91，tmux=full-repair-v2-20261117，labels启动PID3277894；现场进程和tmux均存活。先275标签（268技术/格式失败＋7点序问题），后1124动物失败工具，四并发API，不占GPU、不训练。完整小批8/12结果已复用，包括失败。实时看labels_status.json/tools_status.json，不以历史PID判断。
- 实现基点6058ee9＋run绑定的源码哈希/快照；本轮交接提交另记Git。运行/紧凑证据见artifacts/pipeline_full_v1/repair_v2/launch.json与smoke_cost.json，旧166汇总覆盖层保留。未使用或打印API密钥，未改共享依赖。两个历史console等无关改动保留。
- 后续不重复启动：监控同一run，失败先定位；代码/配置/输入相同才用`repair_full_annotations.py run --out RUN --phase labels|tools`恢复。补偿完成后核验剩余标签/人物缺项、冻结198组抽查与错误组扩查，完整数据发布后停止。当前不是全库存验收完成，不启动训练。


## 2026-11-17 定向修复小批正在运行

- 用户新目标为尽可能完成全库存标注，API优先。冻结原run不改，旧任务已退出且本机无并发写入者；修复基点6058ee9，host pengxingchen-91。同任务分支不变，原有两个console和未跟踪产物保留。
- 发现坐标单位不遵从实例：dog046 API给出像素位置，旧渲染当归一化坐标导致偏位；部分标签失败仅因anchor_points对象/数组格式。不能据此把所有失败自动改成功。
- 新入口/方案见[pipeline_full_repair_v2_plan.md](pipeline_full_repair_v2_plan.md)。固定8标签/12动物工具小批run=`artifacts/runs/20261117T033456Z_pengxingchen-91_full_repair_smoke`，tmux=full-repair-smoke-20261117；tools PID3274786，仅API四并发，无GPU/训练。先tools后labels，当前真实进展读各phase_status.json和实际进程。
- 下一：核验小批实际视图与恢复，再冻结全量补偿；不可将API审核或本轮小批称全库存验收完成。旧166覆盖层与原始资产保留。


## 2026-11-17 汇总修复完成，最终数据验收仍待执行

- 独立离线核验166缺失源图，重建332题汇总：217可用/115真实回退；原2513+166=2679源汇总齐全。新API/GPU调用均0，旧raw/状态未改，覆盖层artifacts/pipeline_full_v1/reconciliation_v1必须由后续发布显式读取，不能继续把旧pending166当真实未执行。
- 1515未解决按优先原因分类：268技术失败、515答案分歧、416几何/结构不一致、316语义不确定。动物1124回退中1063审核拒绝、53几何无效、7API错误、1审核不确定。机器审核理由不是独立真值。
- 本轮仅汇总修正与诊断，计算已结束，无新训练/模型进程。分支research/visual-agent-rl-v1-20261024，host pengxingchen-91，修复基点a89ca35；冻结推理基点253845f不变。保留两份无关历史console及其他既有未跟踪文件。
- 下一阶段：技术失败定向补偿→动物实际定位/坐标诊断→语义/几何问题核验→198组抽查及必要扩查→完整数据发布。详见[pipeline_full_reconciliation_v1_report.md](pipeline_full_reconciliation_v1_report.md)。未完成这些步骤前不称全部标签合格或启动训练。


## 2026-11-17 当前核查：自动计算已退出，标签完成，人物汇总仍有166项未收口

- 同一正式run于北京时间11月16日21:13完成3944张标签流程；实际annotation文件3944，2429 API候选/1515未解决，仍非最终接收。编译后2124张形成3008道候选题，另外305张有候选标注但未形成完整任务记录。历史1893张复用另计。
- 动物工具1858项全部执行，734可用/1124原图回退。人物GPU候选阶段已完成2072条、1036次唯一候选计算，997.884秒；没有训练。
- controller于北京时间11月17日05:35进入awaiting_actual_assistant_review并退出，任务tmux不再存在；不是仍在后台运行。human_tools_status仍为resource_blocked、pending166，不能将controller末状态当最终完成。
- 只读核验166个缺human_tool汇总的源图：每图两个问题且全部候选文件均存在。源码human_tool初始化failure=candidate_not_run；面部API成功结果不含failure，rec.update未清除该默认值，最终被错误判为resource_blocked。已核验两个实际案例API工具成功却缺源图汇总；选择API失败分支也保留同默认值。应逐项重建真实结果汇总，不盲目重跑GPU/API或把所有166项当工具成功。
- 下一：独立版本修复/核验汇总状态，保留原raw与旧状态；再进行冻结198组抽查及必要错误组扩查、正式数据审计和发布。本次仅进展检查，未改冻结runner、未新增API、未启动训练。原运行成本/raw仍保存在NAS；此阶段尚未最终验收。

## 2026-11-15 22:16进度核查：API故障停机后已按原配置恢复

- 现场发现原controller在北京时间15:06因连续连接断开/120秒读取超时熔断退出，tmux已结束；不是SSH断开。59/3944标签流程落盘，32候选/27未解决，非59全部接收。停机约7小时没有新增计算。此前“已启动”不表示整个期间持续正常。
- 单次低成本API服务探测HTTP200且JSON正确，核验原host/PID退出、源码/配置/输入身份不变后，同run、同tmux恢复；未清空失败或重跑已完成记录。新labels PID3168475；实时看run/labels_status.json，不依赖旧PID。探测/恢复证据见artifacts/pipeline_full_v1/service_probe_20261115.json及resume_20261115.json。
- 原正常运行段实际吞吐约104图/小时，剩余标签约37小时；建议按35–45小时预留。后续动物/人物工具生成与审核另需时间，自动全流程暂按3–5天粗估，前提是API恢复稳定且GPU阶段有空卡；最终实际抽查另算，不承诺具体交付日期。
- 没有修改冻结runner、提示或模型，也没有启动训练。任务恢复中，仍未全量验收。最新状态以同一正式run为准。

## 2026-11-15 当前任务：全库存API标注已在tmux运行，尚未验收完成

- 用户授权全部现有项目原图，动物独立原题二/四选项流水线，API优先，保留历史划分，新增来源70/10/20。不训练、不下载、不开展标记效果消融。协议见[pipeline_full_v1_protocol.md](pipeline_full_v1_protocol.md)。
- 主机pengxingchen-91，分支research/visual-agent-rl-v1-20261024，开发基点87fe296＋新版源码；旧V8已结束，旧两份console无关dirty保留。无其他本任务写入者。
- 实际库存5837唯一原图：1893复用历史接收、3944待处理（人物2086/动物1858）。data/annotations/pipeline_full_v1/status.json。额外近重复审计发现11对/19图，保守训练禁用而不改旧划分；历史评价保持隔离。
- 首次smoke 13次非JSON输出触发熔断退出；v2遇length空输出，核验本任务PID后停止，原始失败/in-flight成本未知均保留。v3显式用户JSON要求、8192输出上限、至少120秒timeout，6图完成：4候选标签/2未解决，6采用工具视图已实际看；隐藏眼睛无虚构目标框，马腿工具拒收。smoke原图六张已看，记录在smoke_v3/assistant_smoke_checks.jsonl。
- 真实resume labels后请求数/所有raw哈希完全不变，零新增API调用。核心/恢复测试通过，最终完整测试日志artifacts/pipeline_full_v1/tests.log。smoke全部进程已退出，GPU已释放。全量尚未发布接收结果。
- 新入口scripts/annotation/pipeline_full.py controller四并发/原子保存/有限重试/身份冻结，阶段串接至awaiting_actual_assistant_review，不自动final。全量run启动后以artifacts/pipeline_full_v1/full_launch.json、run/controller_status.json和实际host/PID为准，不重复启动。
- 正式run已启动：`/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261115T062944Z_pengxingchen-91_pipeline_full_v1`；tmux=`pipeline-full-v1-20261115`，host=pengxingchen-91，labels PID=3161935，推理源码提交=253845f2e46dc14acc0d9f1c0f88d4e64512747f。阶段labels，现场已完成3/3944（动态以run状态为准）；controller会继续动物观察、人物候选/观察及报告。后台运行期间禁止改绑定源码、重复启动或publish。
- 下一：tmux全量完成后实际抽样及错误组扩查，核对最终输入/标签/工具/隔离，publish与中文报告/提交。用户已授权全部队列，不需再次确认；不得把后台任务或API provisional称最终完成。源图在NAS，紧凑库存/失败/测试证据入Git。

## 2026-11-10 当前交付：V8剩余271题修复完成

- 最终权威清单：`data/annotations/pipeline_1k_tool_recovery_v8_final/manifest.json`。本轮271全处理，165新增采用、106原图回退；全量2600题中2494可用（95.92%），原2329成功逐条不变，输入/标签/划分不变。详见[报告](tool_recovery_v8_report.md)。
- GPU真实候选→API选择→实际V3→独立API审核全部结束。14冻结抽样及已知错例回看触发group11整组20题检查，共33题实际助手检查；167初审通过中2条错脚撤回。`v8_reviewed`中间版本保留但已被`v8_final`替代，不作为最终入口。
- host pengxingchen-91，run `artifacts/runs/20261110T091840Z_pengxingchen-91_tool_recovery_v8_full`；源基点be0a728＋run绑定源码，checkpoint交接2c0ebfa，最终交付SHA另见Git。任务tmux/计算已退出，无GPU占用/等待器。
- 独立几何/原始记录/整数/输入哈希、页面及399项完整测试通过；资源/成本/最终检查见artifacts/tool_recovery_v8。实际助手来源，evidence_verified=false，不将工具可用当回答提分。
- 当前分支research/visual-agent-rl-v1-20261024；两份无关历史console改动保持。阶段已结束，不自动训练/扩图/重复API；下一阶段需以最终清单开展授权实验。本轮不足为106实际失败，非未启动任务。

## 2026-11-10：V7全量修复交付完成

- 当前权威最终版本：data/annotations/pipeline_1k_tool_recovery_v7_reviewed/。774旧失败全部处理，503采用修复/271原图回退，全量2600题、2329工具可用、1826原成功保留。train/dev/final恢复386/44/73；标签与划分不变。详见tool_recovery_v7_report.md。
- 全部41技术补偿完成，增加21通过；冻结39抽样＋错误组20题扩查共58唯一题，补偿变化2题复看，3条错目标已实际撤回。无需继续重跑任何API或补偿。399完整测试通过，页面及独立整数复算通过。工具可用不等于答题提分，evidence_verified=false。
- 所有API/CPU计算与自动收尾已结束，数据、页面、资源及最终测试核验通过，提交推送当前任务分支；不启动训练或下一轮搜索。历史下述运行状态仅保留作时间线，不是当前指令。

- 06:19 UTC：首轮固定39样本实际视觉核查完成（base_visual_check/assistant_checks.jsonl），group31抽样发现错脚，已扩查全组20题（group31_visual_check/assistant_checks.jsonl）。确认3条错目标：mq_8d3c002889ea5f2051c3_screen、mq_1c305bf8e3c9f139519c_body/screen；必须从最终采用清单撤回，不改标签、不伪造修复。目前仅记录，尚未发布撤回。补偿run=20261110T061412Z_pengxingchen-91_tool_recovery_v7_technical_completion，PID3048589实际存活，16/41；operations_v3 PID3048056运行。补偿结束后对最终39抽查视图核验身份，变化样本重新看；最终发布需纳入三条撤回，并完成页面/报告/测试/推送。

- 首轮发布现已完成：2600题保持完整、1826原成功保留，774失败中485通过API审核、289仍不可用（138未选择、55不确定、83拒绝、8姿态不足、5审核技术错误）。这是技术补偿和最终抽查前计数，不能作最终验收。operations_v3 controller PID3048056正在独立导出审计；原API/render/audit均已结束，无重复调用。完整测试398项通过32.315秒。

- 06:12 UTC：628审核全部完成，初次report发现generated.jsonl第261行569字节NUL损坏，停止发布，operations_v2也按失败退出。已用真实候选/选择和完整视图元数据重建，整文件SHA精确等于原render_status的bffc3fdd…，未更改预期哈希；损坏gzip/失败状态/证明保留在integrity_recovery。只重启report/publish（不重跑任何API或工具），report774已完成；收尾权威路径改为operations_v3/status.json、tmux tool-recovery-v7-finalize-v3。最终任务仍未完成。

- 05:54 UTC修复收尾监控读取竞争：旧controller 3037083因读取半写入JSON退出，失败记录保留，主audit PID3040407一直正常。新增短暂JSON读取重试及回归测试；在tmux tool-recovery-v7-finalize-v2重新启动纯收尾controller，PID3044406，权威状态改为artifacts/tool_recovery_v7/operations_v2/status.json。旧operations只作失败档案；不要重复执行其步骤，API审核没有重跑。修复后完整unittest 398项通过（33.199秒），日志已更新。

- 05:51 UTC现场核验：candidates/select/render均完成774条；生成628条待审核观察，audit已292/628，PID3040407命令与run一致，自动收尾PID3037083仍运行。当前源码完整unittest 397项通过（27.975秒），日志artifacts/tool_recovery_v7/tests.log；最终数据及视觉抽查尚未完成，不能将生成数当修复通过数。

- 用户对GPU资源询问回复“暂不共用，保留进度”；已按不共用GPU执行。当前全量及自动收尾采用第三方API＋CPU，没有GPU依赖，进度与原始记录持续保存；未启动任何GPU共享任务。

- 自动收尾控制器已由原PID3037083转为tmux `tool-recovery-v7-finalize-v2`，host pengxingchen-91，PID3044406；权威阶段看`artifacts/tool_recovery_v7/operations_v2/status.json`及实际句柄。它等待原V7正常publish并退出后，自动独立导出、执行唯一一次技术错误补偿、发布`pipeline_1k_tool_recovery_v7_completed`、独立审计和生成39组固定抽查图。不要手动重复启动补偿或publish；未发生语义拒绝重试。最终仍需Codex实际查看抽查图，错误组扩查，测试/报告/推送后才可完成goal。
- 已确认774条定位响应完整：739结构有效，35技术失败（15超时、1连接关闭、19主体框越界）。候选774条已完成（669有候选，105无候选），API选择阶段仍运行。技术补偿只针对error，用一次120秒请求及1000像素方形坐标适配，不猜测越界旧框、不放宽实际点/审核标准；方案预登记在protocol末尾。
- 最终抽查计划`artifacts/tool_recovery_v7/final_check_plan.json`已在全量结果前冻结：seed20260920，每连续20题随机1题及尾组，共39组。控制器仅生成pending图片，不自动写已核验；补偿后的有效观察进入抽查。新增交付统计/抽查/补偿测试已通过相关检查；全量完成后再运行一次完整unittest。
- 用户明确要求持续推进全部数据修正，主要工作交第三方API，不能以小试作为终点。当前采用[冻结协议](tool_recovery_v5_protocol.md)末尾V7：新API主体框→RTMW真实部位候选→API选择ID→独立API质量检查。无GPU、不读gold、不改原标签/划分/V3；API target_box不进入目标几何。
- 全量run `artifacts/runs/20261110T035307Z_pengxingchen-91_tool_recovery_v7_full`，host pengxingchen-91，tmux `tool-recovery-v7-full`，原候选阶段PID3024595已退出并完成774条，当前API选择运行中（后续PID以各阶段status与实际命令核验）；渲染/审核/report/publish已在同tmux串接。源基点928db324a4f986881b862c0bd3773bc9edbb8b37，新增源码由run绑定快照；交付提交不冒充推理源基点。
- 不重启活进程，不并发改绑定源码；先看run阶段status并核验实际PID/tmux。全部结束后独立导出：`PYTHONPATH=src /root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python scripts/annotation/report_tool_recovery_v5.py --out <上述run> --artifacts artifacts/tool_recovery_v7/full`。新发布路径`data/annotations/pipeline_1k_tool_recovery_v7_api_pose/`，应有2600题、1826旧成功完全保留、774逐题决定；当前尚未发布，不标完成。
- V5候选小试38题30API通过，但全量加载前四卡被他人占用（先约14.4GB，后22.8GB），run 20261110T034040Z保留资源失败，无抢占/等待器。为避免资源阻塞完成CPU/API后端。V6直接API目标框虽8题中6API通过，实际抽查冰鞋框明显上偏，方法拒绝，原记录保留，未发布。
- 当前V7固定前8题功能/质量小试完成：5通过、3无真实可选候选，实际看白衣男子手腕标记合理；API错误冰鞋框不采用。8条旧新API定位响应身份严格匹配后复用（不重复付费），物理调用与部署调用分开。首次V6加载关键字兼容失败保留原raw，修复后新run，不伪造续跑。
- 394完整unittest通过43.622秒；V5页面38卡114图与30通过筛选已核验。V6/V7紧凑raw、几何独立重建及失败归档见artifacts/tool_recovery_v7；完整run/图片仅NAS。最终全量质量抽查、页面/发布审计、报告、文档、提交推送仍待完成。
- 当前分支research/visual-agent-rl-v1-20261024；旧两份console dirty及历史未跟踪产物保留。任务仍active；无需回答此前GPU共用问题，当前流水线不占GPU。禁止标774已完成或将API通过称人工真值/答题提分。

## 2026-11-10 当前：V4真实恢复小试完成，质量不足，未推广全量

- 本轮按用户偏好由.env第三方API完成主要解析/审核，Codex实现隔离与最终核验；报告见[真实恢复小试](tool_recovery_v4_smoke_report.md)。固定48训练题：38旧失败/10旧成功（纠正口头40/8）；旧成功完全保留，38尝试生成23标记、15不可用，API仅3通过/20反对。不可将23生成数当可靠修复数。
- 主要问题：长关系目标查询会匹配整个人；Codex抽查滑雪者脚目标确认整人误框。另2题“左边”被校验误拒绝、1次API SSL EOF保留。原标签/划分/V3均未变，正式774失败仍未发布修复，不启动训练。
- run artifacts/runs/20261110T030042Z_pengxingchen-91_tool_recovery_v4，host pengxingchen-91，源基点53a16566faacfd0566bc6abb338ba6470e74eef3与新增快照绑定。translate PID3018295/tools PID3018623及后续审核已退出，tmux结束，无占卡/等待器。
- 61次API调用报告57963tokens/387.112秒；100本地组件调用/GPU worker29.970秒。385完整测试通过22.550秒，48卡90图页面与20条拒绝筛选通过；raw与独立审计见artifacts/tool_recovery_v4_smoke。完整PNG/run仅NAS，压缩raw/资源哈希入Git。
- 分支research/visual-agent-rl-v1-20261024，无关console与旧未跟踪产物保留；交付远端SHA以最终消息为准。下一阶段仍训练集：修复部位候选检测/关系消歧与方向校验，再验证定位质量；质量未解决前不冻结推广774，不增加人工审批。

## 2026-11-10 当前：V4失败诊断/API审核小试完成，真实工具修复待执行

- 用户新授权：尽可能修复774题工具失败；主要图像标注/审核使用/root/nas/spatialframe/.env模型，Codex负责最终核查。按tool_repair_v4_plan.md续接，不要求人工逐图审批，不扩数据/训练。
- 原正式数据与V3均未变。774失败=训练610、开发64、评价100；训练查询失败原因主体结构185、目标类别50、否定22（重叠），优先角色/手腕膝盖解析。检测细分尚需真实raw核查。
- API小试固定24训练源组/48独立题，claude-fable-5，全部HTTP成功且可解析；与旧标签body13/24、screen23/24、配对13/24，总36/48，uncertain1。不是独立准确率，不能让API自动重写身体左右；Codex已看2张分歧原图确认真实错误。API承担初审和离线质量建议，身体分歧保留供最终核查。
- 首次700token截断3条保留失败run 20261110T022800Z_pengxingchen-91_tool_repair_v4_pilot；相同队列2200token/短英文格式的新run 20261110T023200Z_pengxingchen-91_tool_repair_v4_pilot完成48条，raw SHA=6e7322c1985e9bc840131219a0d08d2d6afd5525bf1af2ebb10e012f090d92c6。原始响应/usage、packet/config/prompt、比较、独立审计、页面与测试见artifacts/tool_repair_v4_pilot。
- 最终API报告61184tokens、请求时间合计590.577秒，不含失败/未知在途费用；未返回账单金额。pengxingchen-91 PID3015676/3015940均退出，无GPU/训练/等待器。382项完整unittest通过（43.267秒），页面48图片/36一致/12分歧筛选核验。
- 分支research/visual-agent-rl-v1-20261024，源基点3f080095af0bd50facd74ae1b0055ee690887ccd，实际新增源码由run快照绑定。两份无关console dirty保留。完整结果见tool_repair_v4_pilot_report.md。
- 下一已授权阶段：独立V4仅作旧失败回退，补训练查询词汇、细分检测失败、真实姿态有限回退及小型真实工具smoke；保持旧成功1826条不变、渲染仍V3。冻结后才跑全部774题及API离线观察质量审核。不把本次API审核当工具恢复：当前恢复工具题数仍0，V4尚未运行。

## 2026-11-09 当前：千图数据和2600题V3验收完成，停止本阶段

- train1000/dev100/final200唯一源图，共2600题；四层分别250/25/50，输入/监督SHA未变。数据独立审计通过，来源、几何和1008助手签名证据见delivery_data_audit。evidence_verified=false、independent_final=false，助手不冒充人工。
- 原run 20261108T200729Z_pengxingchen-91_pipeline_1k_v3_completion已complete，550条真实raw，326 ok/224 unavailable，5066.386秒，1154组件调用；pengxingchen-91 PID2938395已Zs退出、tmux会话结束，无计算/等待器，无训练。不要再次publish：已发布，bound的旧观察SHA不再适用于第二次发布。
- 当前2600题观察身份齐全：1826 ok/774 unavailable（438 detection_failed、294 query_unavailable、42 pose_missing），旧2050复用+550新执行；14过时留档，共2614条。新增raw SHA=6e740ce4a4fa39be9715bf6df0b517df220d5f459bdfa02e08bcd7f9b9dd3f83；正式observations SHA=e71f2d8a0b0edfc914d8e4ccbb6421a3d87bc60f41ad6e15ef5cd0d6115287b7。publication_audit独立复算旧前缀、当前分母、输入身份；工具可用不保证定位正确。
- 页面已刷新并修复外部图片路径：1300正式卡、3954图片路径全部存在、81外部源图实际加载及筛选通过，临时localhost服务关闭。完整unittest380项通过（21.672秒），见tool_completion/delivery_tests.log。中文最终数据报告见pipeline_1k_v1_report.md。
- 分支research/visual-agent-rl-v1-20261024，交付前源基点85fa4e00e95f52b97368e5c80569b44d10b94ea2；推理基点与源码快照见run/config，不以交付SHA冒充。两份无关console dirty保留。
- 最终资源索引逐文件SHA、数据独立审计全部bindings、新raw gzip解压550条与原SHA再次核对通过。数据与工具交付已完成；当前分支正常提交推送，远端SHA以最终交付消息为准。不再扩数据、重跑模型或启动SFT/RL，后续训练另行安排。

## 2026-11-09 当前：数据独立审计通过，原550题V3进程继续运行

- 原正式run仍为artifacts/runs/20261108T200729Z_pengxingchen-91_pipeline_1k_v3_completion；pengxingchen-91实际PID2938395与命令一致，tmux=pipeline-1k-v3-completion。本轮核查已从10推进至28/550（以实时status/raw为准），无重启、无修改运行源码或输入。尚未publish，正式工具覆盖仍2050题。
- 新增只读audit_pipeline_1k_delivery_data.py，按实际文件复算1300唯一像素源/2600题、全部配对/图像哈希/可读性/框和关节点/身体标签/画面锚点、来源组件/cohort/历史评价保护、1008个当前扩充助手签名与正式几何完全相符。结果delivery_data_audit.json=passed；训练四层250、开发四层25、评价四层50。
- 审核来源计数：147源有实际历史human_review记录，1153为assistant_only（其中145有既有用户批次确认，但不冒充逐张人工）；全部保留evidence_verified=false。历史暴露索引是稀疏历史表，927新候选不在索引中，来源由冻结候选与当前审核记录追溯，不能据此宣称独立来源。independent_final=false。
- 首次诊断按单一坐标数组/全覆盖暴露表假设读取，误报了145份嵌套position/available格式和927条稀疏索引缺项；已依据历史真实schema修正审计读取，保留delivery_data_audit_initial_schema_diagnostic.json。没有改写原标签、几何、输入或暴露记录，也没有把诊断误报当数据质量失败；修正后的全部几何/签名/分层检查通过。
- 当前数据审计只证明结构/几何/来源记录一致，不替代历史视觉审查，不证明550题工具已完成。源基点70287ee6eee9639b08b64c2189a262b14ce7d404，分支research/visual-agent-rl-v1-20261024；两份无关console dirty保留。完整unittest 380项通过（22.825秒），见delivery_data_tests.log。
- 下一继续监督同一run至终态，按下一节完整raw核验后publish，再刷新verify/report、外部图片路径、资源索引、工具独立复算和中文全量交付。不要重跑模型、提前发布或标记goal完成。本轮不启动训练。

## 2026-11-09 当前：550题真实V3补齐已启动，尚未发布

- 新增complete_pipeline_1k_tools.py独立prepare/run/publish入口，只将正式image路径/问题/身份字段送入冻结DenseLocator和V3 render，不读取监督标签/审核几何。严格核对旧raw、tool_verification、backend源码/映射、旧视图哈希、全部输入图片及实际模型文件；2050题可复用，550题新执行，14过时记录保留。运行输出仅在独立run，完整正式raw核验后才允许publish；无resume，不混入smoke结果。
- 重要实际配置：历史冻结后端明确device=cpu（DINO与RTMW均CPU）。本轮保持相同实现/配置，没有切GPU或回退算法；此前计划中的空闲GPU检查不适用于这个冻结CPU后端，无占卡、无GPU等待器。模型只读现有本地路径，不下载/安装。
- 真实smoke run=20261108T200328Z_pengxingchen-91_pipeline_1k_v3_completion_smoke，2题覆盖旧图库和外部来源路径，2 ok/6实际组件调用，31.385秒；已查看2实际V3图片。只证明路径和运行功能，不将自动定位当审核真值；工具输出未人工修正。smoke PID2937404已退出。新增3项身份/输入/视图检查通过，完整unittest 380项通过（22.624秒）。
- **活动正式run**：artifacts/runs/20261108T200729Z_pengxingchen-91_pipeline_1k_v3_completion；host=pengxingchen-91，tmux=pipeline-1k-v3-completion，PID2938395（本机实际核查命令一致）。status.json当前running，目标550条，逐条写new_observations.jsonl/PNG/status，尚未正式发布。不要重复启动、改写runner/当前inputs或旧observations；观察超时不等于进程退出。实时数量以该run/status.json和实际PID为准。
- 运行源基点4396f521e9f9398ce7999b84d47925f315a13fa4，新runner源码快照/哈希在config绑定，后续handoff commit不是推理源基点。分支research/visual-agent-rl-v1-20261024，无关两份console dirty保留。启动记录和紧凑配置/550题packet、smoke raw/审计/测试见artifacts/pipeline_1k_v1/tool_completion/。全部新raw/图片和旧观察快照留NAS，任务未停止，不作已完成交接声明。
- 正式仍1000/100/200源图、2600题，inputs SHA=478c84871c8f4ce43482ed53721f7891cbe191319661cf7eafa4f09e9f4c2edd，supervision SHA=cd2709b697d55808c9a61fc4d2bdfc342bfa801f2a9095b511a651412b72c782未改；工具正式仍2050有效/550缺项/14过时。数据历史暴露和evidence_verified=false不变。
- 下一先核查同一run/PID真实状态并监督至终态。complete且550题分母/raw/视图/模型配置一致后执行 `PYTHONPATH=src /root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python scripts/annotation/complete_pipeline_1k_tools.py publish --out artifacts/runs/20261108T200729Z_pengxingchen-91_pipeline_1k_v3_completion`；不能提前publish。随后独立复算、刷新verify/report及外部图片路径页面、资源索引、全量数据验收和中文交付。失败保留，不自动restart同目录；不得运行旧compile_reviews或启动训练。

## 2026-11-09 当前：千图数量达标，真实V3观察补齐待执行

- 正式已达train1000/dev100/final200，共1300源图/2600配对题；训练上肢左/右、下肢左/右各250。按冻结rank新增唯一commons_193154183（上肢左），没有挪评价来源、改题追分或重复相关图。停止继续扩图/预标注，保留未接收候选。此处数量达标不等于完整资产交付完成。
- v5新36图与5800图库实际SIFT原图/镜像72查询，244.748秒，25检索关系全查看：6相关组件、3绘画复制、15卡片模板误匹配、1同活动不同主体cohort。无历史图库跨库匹配被检出，不代表独立性已被证明。另14来源疑问全实际看图/元数据：10组件、4cohort；儿童同帧裁切虽日期元数据冲突仍同组件，不重复入库。
- 检索run=20261108T195358Z_pengxingchen-91_pipeline_1k_final_duplicates，PID2936286/tmux结束；无GPU/训练/等待器。v2–v5版本化来源图含330下载源、121标签审核、105有效、100有效组件代表/5备用，保留旧80正式外部代表，当前外部正式源81；旧来源图/回执保持原样，human_review=null/evidence_verified=false。
- 入库run=20261108T195835Z_pengxingchen-91_pipeline_1k_final_compile；旧正式快照SHA=1eab3c6b9106b5e48464ebc22c6631250aee5b7436b326581d47599471f5975b。独立核验旧输入/标签/几何/分配/暴露前缀未改，旧观察完全相同；组件唯一代表、cohort仅train、图片/来源哈希、输入白名单通过。二次编译无新增。页面实际加载81外部图、3404图片路径可解析、筛选通过，临时服务已关闭。
- inputs SHA=478c84871c8f4ce43482ed53721f7891cbe191319661cf7eafa4f09e9f4c2edd；supervision SHA=cd2709b697d55808c9a61fc4d2bdfc342bfa801f2a9095b511a651412b72c782；source_isolation_v4 SHA=0823d815803a9720ceaff4e95a1958e8201f50a1d65fcd3f7c800ea255a86dc2。V3仍2050题身份有效、550题缺项、14过时记录保留；旧tool_verification不能作为当前完成证明。
- CPU阶段结果见final_duplicates_*、final_source_relations/及final_compile_*；源基点46b3debfc25cf885424f69882765a0f6efa9d5c8，分支research/visual-agent-rl-v1-20261024，主机pengxingchen-91；无关两份console dirty保留。完整unittest 377项通过（21.421秒），见final_compile_tests.log。旧status的candidate_sources等历史字段不是最新外部库存，页面215排除/23reviewed不代表全部未接收源。
- 下一阶段仅补550题真实V3：新增独立路径适配入口读取当前inputs.image，不能运行旧compile_reviews覆盖正式数据，也不能用审核几何/答案选人或造标记。冻结模型/配置与输入身份，证明一致才复用2050题；旧14记录留档，失败样本也保留。实际加载前检查单张空闲GPU、tmux运行、无卡最多等60秒。最后完整验收2600题、分层/来源/历史暴露/监督隔离、工具raw/页面/中文报告和资源索引。不得因数量达标就标记goal完成；不启动SFT/RL。

## 2026-11-09 当前：v5冻结5图真实预标注与标签核验完成

- 按冻结5题执行既有DINO/RTMW路径适配入口，5/5 ok、共6人物候选；run=20261108T195001Z_pengxingchen-91_pipeline_1k_topup_remaining_preannotation，GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2。pengxingchen-91 PID2935472与tmux已退出，无计算/等待器，GPU已释放。
- 实际逐张查看5原图、2机器姿态表和2修正叠图。4有效：commons_193154183、190680240、89802826为身体左；23087838为身体右。commons_30149377目标手套被右边缘裁切而排除，原题保留，未改问另一只手凑数。遮挡/图外膝踝髋、肘腕置空，保留点逐条等于实际raw，不补造几何。身体标签为助手视觉核验，不把机器预测当独立证据。
- v5/review_batch01保存seed20260920尾组计划、全5助手签名、原图/raw/叠图哈希和独立核验；passed_review_groups全5通过（包括已明确排除项），4有效标签仍accepted=false/source_isolation_pending=true，human_review=null/evidence_verified=false。这是4个有效候选，不是4张正式新增。
- packet SHA=7025d8376840e680377575cda5e8a6d2338eca0ac5a480b7f55da4a941a25e8a；raw SHA=c172e68f8105ad9b0a31d216b0e0dd2cf8e57ef71050313aec94eac27664c97c，gzip SHA=964bcb0f2ef6f24f58152f3e3f60ed91b3e42ebb58cce96e37ac2ada5548cc2f。紧凑run/path_adapter/raw/status/审计见topup_remaining_preannotation，完整原run/图片/叠图留NAS。377项完整unittest通过（21.210秒）。
- 正式仍999/100/200，缺上肢左1、548题V3待补；inputs SHA=3fcc9ca6b82766544725caf43f41f630bc3c3a0b5247d3c3961e07a98370cdd9和supervision SHA=548b73c6bb488be9c8cb6d7f88822242345e78479f222907b86b4e967e52a361未变。源基点3ec21b5a16694cffedb764b13adab9822a032c84，分支research/visual-agent-rl-v1-20261024，无关两份console dirty保留。
- 本轮5图标注阶段完成。下一对v5下载36图与旧库做来源/近重复审查，明确14个初筛来源待核项；版本化合并v2–v5来源图，保留旧代表/组件/cohort，然后按冻结rank从合格左侧组件补最后1图。不得仅凭无精确重复或有效标签直接入库；不重跑5图预标注。之后路径适配真实V3补缺与全量验收，无SFT/RL。

## 2026-11-09 当前：剩余44候选获取及36图初筛完成

- 续接原v4冻结队列未尝试rank319–362，独立v5保存；44项全尝试，36成功/8失败（thumbnail dimensions mismatch），未重试旧失败或覆盖旧资产。实际run=20261108T194330Z_pengxingchen-91_pipeline_1k_topup_remaining，pengxingchen-91 PID2934506/tmux已终止，无等待器/GPU/训练。全部135条v4队列现已尝试，不能再称还有44未尝试。
- 下载独立核验：44条与原队列扣除旧91条后的顺序完全一致；36图可读、尺寸/图片哈希/元数据哈希正确，跨批精确字节无重复。原图来源分辨率保留original_resolution=false，未伪装原始分辨率；失败尝试文件与元数据保留。v5 queue SHA=df7754d09414d6f313f200fe35e493e4a9c6c74ac059fb888014bb62590ff91f；downloads SHA=dea75efe29a3f5547a204e4151fd755d9a0d6f129b87ed74e3da5f86d38d89a1。
- 实际查看9张联系表覆盖全部36成功图：5进入无答案预标注队列，14待来源关系，17因裁切/绘画/无主体/目标不清等排除。5图按原rank为commons_30149377、193154183、190680240、89802826、23087838。尚未执行真实预标注/左右标签/组验收，不能当5张已接收。packet SHA=7025d8376840e680377575cda5e8a6d2338eca0ac5a480b7f55da4a941a25e8a；输入字段白名单核验无答案/几何/身份字段。
- 正式仍999/100/200、缺上肢左1、548题V3待补；inputs/supervision SHA与上一入库记录完全一致。全部新记录为助手筛查、human_review=null/evidence_verified=false/accepted=false。源基点6cfa3c7705f9ba5b5c44b5b1e887a5f979e22162，分支research/visual-agent-rl-v1-20261024；两份无关console dirty保留。
- 本轮下载/初筛阶段完成；紧凑证据见topup_remaining_sources_audit.json及topup_remaining_screening/，全图和9联系表留NAS。测试见topup_remaining_sources_tests.log及最终topup_remaining_screening_tests.log（377项通过，21.402秒）。
- 下一真实DINO/RTMW处理冻结5题，逐张原图/姿态核验和seed20260920尾组抽检，保留助手签名；同时对v5新源与旧图库进行来源/近重复审查。只有有效且独立组件代表、符合剩余配额才入库，不能按希望的答案改题。够1张后停止扩充，再新增路径适配入口补真实V3，保留失败并全量验收；不启动训练。

## 2026-11-09 当前：v4来源合并与正式入库完成，训练999图

- 合并v2/v3/v4共294下载源、116标签审核、101有效标签；版本化source_isolation_v3保留旧组件ID/63正式外部代表，区分组件与cohort。96个有效组件代表、5个相关备用；7个新cohort链接只约束train，不压成单图。旧来源图和审核记录未改。
- 按冻结rank及配额正式新增17上肢左图/34题；当前train999/dev100/final200，共1299源图/2598题。训练上肢左249，其余三层各250，仍缺上肢左1。外部正式源80。保留human_review=null、evidence_verified=false及历史暴露，最终评价不宣称独立。
- compile run=20261108T194002Z_pengxingchen-91_pipeline_1k_topup_compile；快照SHA=78d7903b438d06cfc1154c750608c3736d79b8f9a5ed715be5bbc5d36efde14b。独立复算旧输入/监督/几何/分配/暴露前缀均未改，旧observations完全相同；新增图片/来源哈希、模型字段白名单、组件唯一代表/cohort同集合核验通过。第二次编译无新增，未改写结果。
- inputs SHA=3fcc9ca6b82766544725caf43f41f630bc3c3a0b5247d3c3961e07a98370cdd9；supervision SHA=548b73c6bb488be9c8cb6d7f88822242345e78479f222907b86b4e967e52a361；来源图SHA=dc1752e11a91475238c48a39aac82a94deb64abaffc9a520421c20757e219a27。V3当前2050题有效、548题待补，14旧记录保留；旧tool_verification不能作为本版完成凭证。
- 页面实际加载80外部图、核验3403图片路径、筛选正常；临时127.0.0.1服务已关闭。页面包含1299正式、215排除、23历史reviewed卡，不代表全部外部未接收库存。旧status中candidate_sources等历史库存字段不能解释为最新总数。
- 代码/报告核验见artifacts/pipeline_1k_v1/topup_compile_{audit,independent_audit,browser}.json及topup_compile_tests.log。完整unittest 377项通过（26.357秒）。本轮仅CPU编译与核验，无GPU计算/训练/等待器。主机pengxingchen-91，分支research/visual-agent-rl-v1-20261024，源基点7124d24d0df38e20b688e5852de8cdf70e61ac74；两份无关历史console日志dirty保留。
- 下一阶段：从冻结未尝试44项按原顺序继续取样，真实预标注/助手核验及来源审查后补足1张上肢左；不能重复儿童系列或挪评价图凑数。之后独立路径适配入口补真实V3缺项，保留失败，最后全量验收/报告。不要运行旧compile_reviews覆盖正式外部资产，不重跑已完成25预标注。不启动SFT/RL。

## 2026-11-09 当前：恢复5图真实预标注和逐张标签核验完成

- 对冻结恢复队列5图复用既有路径适配DINO/RTMW入口，实际在GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2运行；5/5 ok且各有真实姿态，共8人物候选。run=20261108T193003Z_pengxingchen-91_pipeline_1k_topup_recovered，主机pengxingchen-91 PID2932744/tmux已退出，GPU已释放，无训练/等待器。
- 实际逐张查看5原图、2原图/姿态表和2修正叠图，5均标签有效：身体左3（commons_172816081、175991111、80951588）、右2（100254930、167942003）。保留原问题及明确主体/目标的中文配对题；遮挡或画面边缘不可确认的膝踝/髋/肘置空，其余点与原始预测逐条一致，没有补造坐标或按配额改变问题。
- v4/review_batch02保存真实原图/预标注记录/叠图哈希、助手回执、seed20260920尾组计划和全5逐条签名；错误组授权仍为助手而非人工，human_review=null/evidence_verified=false。新增5均accepted=false/source_isolation_pending=true；旧25预标注不重跑，现v4累计25标签审核/22有效（左18右4）/3排除，这不是22正式新增独立源图。
- packet SHA=4924a760c31ac6ecd06b27f20e4b3907d1f322123cc5cc16a992791569ac4156；raw SHA=b8d74f396e3be944f1985d78fcc3d277fbf42cada710c5c0aa419914eb3f4f63。紧凑run/path_adapter/status/raw gzip及原图/解压核验在topup_recovered_preannotation；准备状态保留prepared_state，实际机器终态preannotation_status.json与标签状态分开记录。完整原run/source留NAS。
- 正式仍982/100/200、缺上肢左18、514题V3待补；inputs SHA=524aa391ba8b3d1a8bdfa09555220ea7d131dba4e74893fb054e144a5de24d50和supervision SHA=c4a7719a98050c8c8ea6a8e0d5d02245a3e30ab9d44532b62662f1b75bffcadc核验未变。已知儿童系列含相关有效备用，须来源组件选择后才计算实际缺额。
- 源基点d519c78fc14da9fe903b43a2b457825459bb6f59，分支research/visual-agent-rl-v1-20261024，无关dirty保留。完整测试见topup_recovered_preannotation/review_tests.log；本轮恢复标签阶段完成，千图目标仍未完成。
- 下一合并v2/v3/v4版本化来源图，保留历史代表/组件ID；将16来源组件链接与16检索关联加入组件，7cohort链接仅约束同集合，复制绘画维持排除，不能把cohort强制压成一个代表。接着适配编译v4多批签名标签，按冻结rank补配额，核对实际余缺后从未尝试44候选补位；最后真实V3与全量验收。不启动训练。

## 2026-11-09 当前：v4全80近重复检索及来源关联核验完成，恢复5候选待标注

- 独立audit_pipeline_1k_topup_duplicates.py复用原SIFT/几何参数，核验5470历史+160 v2+54 v3+80 v4共5764图，80新图原图/镜像160查询，真实CPU251.746秒。run=20261108T192042Z_pengxingchen-91_pipeline_1k_topup_duplicates，主机pengxingchen-91 PID2931939/tmux已退出，无GPU/训练/等待器；原runner不改。
- 34检索候选实际查看5表：16同源保守分组、17旧卡片印刷模板相似但不同姿势/球员（不判近重复）、1同一绘画复制图。卡片/绘画均保留此前有效性排除。未检出跨历史图库的匹配不证明独立性；真实hash/config/source/helper/raw核验见topup_duplicates_run_audit及adjudication_audit。
- 原19来源待审逐项实际比较并核对保存日期/描述：13同场次组件链接、5同名表演者不同日期/场景的cohort链接、1不同人物不关联（Duygu Demir与Inez Karlsson）。额外核查儿童大提琴系列1组件、同赛事不同人物2cohort及森林同日系列2组件，合计24决定=16组件/7cohort/1不关联。cohort仅约束同集合，不仅凭同一人物或共享赛事背景将不同场次/人物压成一个图像代表；所有新cohort只用于训练。新统一来源图尚未编译，旧图不改。
- 依据已核查组件和现有有效标签，从没有有效代表的组件按冻结rank选首个未审核候选，恢复5图：commons_172816081、175991111、100254930、80951588、167942003。队列/不含答案的盲包在topup_recovered_preannotation，packet SHA=4924a760c31ac6ecd06b27f20e4b3907d1f322123cc5cc16a992791569ac4156；状态prepared_not_run，尚未预标注/接收。没有按左右标签或模型表现挑选。
- 正式仍982/100/200，缺上肢左18、514题V3待补，inputs SHA=524aa391ba8b3d1a8bdfa09555220ea7d131dba4e74893fb054e144a5de24d50未变。既有17有效标签仍待来源整合；儿童系列会只保留冻结序首个有效代表，不能直接将15左标签全部计入正式新增。
- 源基点f7b9a824f3821a3683336b9e3b79452c3a2cedc6，分支research/visual-agent-rl-v1-20261024；无关dirty保留。375完整unittest通过（topup_duplicates_tests.log），全24来源记录的原图/查看图/元数据哈希及5盲题白名单核验通过。
- 下一复用v4路径适配对恢复5图真实预标注并逐张核验→合并版本化来源图（区分component/cohort，不调用旧仅支持v2/v3入口覆盖）→编译现有合格代表→按实际左侧缺额获取冻结余44候选→V3与最终验收。本轮来源审计阶段完成，千图目标未完成，不启动训练。

## 2026-11-09 当前：v4的20候选逐张标签核验完成，17有效待来源隔离

- 本轮实际查看20原图/机器姿态面板（7表）、重点原图细节、5初始修正叠图及2修订叠图，完成v4/review_batch01。17 verified（身体左15/右2）、3 excluded：灰衣捕手远肩参照不可靠、金发吉他手目标接近双肩中线、舞台纹身吉他手缺远肩。没有为了补左侧配额改变目标或将右侧样本改成左侧。
- 迷彩射箭图commons_24918027初步怀疑机器左右反转，放大原图核对胸前衣襟/双臂连接后确认持弓为身体右手，未修改真实关节左右；说明已写入回执。两张图修订了主体/目标框（捕手手套超出旧检测框、儿童手指/身体被旧框截断），初始框及初始叠图保留。不可确认的遮挡/画面外关节点置空，其余保留点逐一与真实raw一致，无补造坐标。
- 每条包含原问题、明确主体/目标的中文配对题、助手状态、原图/预标注记录/实际查看叠图SHA和签名；seed20260920的20项抽检组全组助手复核，human_review=null/evidence_verified=false，accepted=false/source_isolation_pending=true。机器成功并未直接变成正式接收。
- 原80首筛统计作为历史保留；其中20预标注候选现17标签有效/3排除，另19来源关联待核查、41初筛排除。17有效不能直接冲抵18左侧缺额：仍需新旧来源关系/近重复检索与冻结rank代表选择，右2也仅配额备用。
- 正式仍982/100/200，缺上肢左18，514题V3待补；inputs SHA=524aa391ba8b3d1a8bdfa09555220ea7d131dba4e74893fb054e144a5de24d50、supervision SHA=c4a7719a98050c8c8ea6a8e0d5d02245a3e30ab9d44532b62662f1b75bffcadc独立核对未变。审核完整性见v4/review_batch01/integrity_audit.json，完整unittest见topup_preannotation/review_tests.log。
- 主机pengxingchen-91，源码基点d8bd8312ffc543f69f9a174566b58e6f47bc3444，分支research/visual-agent-rl-v1-20261024；本轮CPU审核，未重新推理/下载/训练，之前预标注进程已退出，无占卡/等待器，无关dirty保留。
- 下一对v4全部80成功图开展新旧近重复检索，处理19来源关联；对需要恢复且尚无有效代表的来源按冻结rank审核备用，不把source_hold当无效。形成版本化来源图与编译后按实际缺额补冻结余44项→真实V3→全量数据验收；千图任务未完成。

## 2026-11-09 当前：80新图首筛完成，20候选真实预标注完成

- 本轮实际查看后40图的10张接触表并保存逐项回执，新增6待预标注、22有效性排除、12来源关联待审；连同前40，80成功图累计20预标注候选、41排除、19关联待审。关联不等于无效或重复，尚待与旧库及本批来源核查；全部accepted=false/human_review=null/evidence_verified=false。
- 20题盲包仅含当前问题和原图身份，不含左右答案或审核几何；原图/查看表SHA及字段白名单审计在topup_screening_all_audit.json，旧前40审计保留。复用既有外部路径适配器，以v4真实图片运行冻结DINO/RTMW：20/20 ok且各有姿态，共68人物候选。机器成功不等于标签正确，尚未逐张签署标签。
- run_id=20261108T190943Z_pengxingchen-91_pipeline_1k_topup_preannotation，主机pengxingchen-91；真实run、path_adapter、压缩raw及独立核验在artifacts/pipeline_1k_v1/topup_preannotation。packet SHA=e1441003cd620a9c5eb783679067fee5a31c47f57a45080252df97fc0285e364；raw SHA=fc7bded3244545280f11fc02d4ad187049aac35c432dd94f6bb305129420a1de。记录逐条与20原图核对，gzip回解一致，完整原run留NAS，冻结runner未修改。
- 指定实际记录GPU及PID见run.json，任务与tmux已退出，GPU已释放，无训练或等待器。源基点0184544ba6f7c25d84c3880fe12a61698a7a161b，当前任务分支不变，无关dirty保留。完整unittest见topup_preannotation/tests.log。
- 正式仍982/100/200，缺上肢左18；inputs SHA=524aa391ba8b3d1a8bdfa09555220ea7d131dba4e74893fb054e144a5de24d50未变，514题V3仍待补。本轮完成首筛/真实预标注阶段，千图任务未完成。
- 下一逐张核验20图的主体/目标/真实关节/双肩及侧别，修订题目保留原文，错误组按授权全组助手复核；随后处理19来源关联及新旧近重复，按冻结rank选代表。合格库存不足再处理冻结余44项，不重跑91旧尝试。版本化编译补18左→真实V3→最终数据验收，不启动SFT/RL。

## 2026-11-09 当前：补缺新队列135冻结，80图获取完成，前40首筛完成

- 新独立acquire_pipeline_1k_topup.py按固定六主题（violin player/cello player/bass guitarist/acoustic guitarist/recurve archery/baseball catcher）、每主题25、许可/署名/尺寸过滤，排除旧227全部来源ID，再seed20260920排序。135新候选冻结rank228—362，不依据答案或模型表现排序。目录pipeline_1k_sources_v4；不是80已标注或已接收图。
- 按序尝试91项，80成功、11失败，达到本批80成功上限后正常退出；44尚未尝试。11失败均实际尺寸与API thumbnail声明不符，实际文件/元数据保留，未当成功图。旧下载清单不改。独立核验80图真实解码/尺寸/哈希、原始SHA1版本、许可/作者、逐项API metadata以及整个冻结顺序，详见topup_sources_audit.json。
- queue SHA=36dc6623ce655263ee74786ace37c3cf330c4dab2597951f29b1e056e7d79129；downloads SHA=ad48e9de3b9b28246884be725549f5a8c7f6861119aae5b854b3653ff8affea9。run_id=20261108T185350Z_pengxingchen-91_pipeline_1k_topup，主机pengxingchen-91，PID2929172及tmux pipeline-1k-topup均已退出；无GPU/训练/等待器。实际源码及helper SHA在config，runner_source快照留存。
- 实际查看前40成功图的10张接触表，14 ready_for_machine_preannotation、19 excluded_validity、7 pending_source_relation。两份无左右答案blind包各7题，模型字段白名单、原图及查看表哈希核验通过；预标注尚未启动，后40成功图尚未首筛。器材特写、裁掉手/双肩、细节不足及绘画等逐项排除理由保存；相似贝斯手、吉他手、射箭场景仅记关联待审，不冒充已证重复。
- 正式仍982/100/200、缺上肢左18、514题V3待补；inputs SHA仍524aa391ba8b3d1a8bdfa09555220ea7d131dba4e74893fb054e144a5de24d50。所有新候选accepted=false/human_review=null/evidence_verified=false。源码基点cbab1ba，分支research/visual-agent-rl-v1-20261024，无关dirty保留；完整测试见topup_sources_tests.log。
- 下一首筛剩40成功图→复用真实DINO/RTMW对盲包预标注（首次需路径适配v4，单张实际空闲GPU）→逐图核验/错误组全查→与旧图库及本批来源去重→按冻结rank编译补18左图。库存不足再尝试冻结44余项，不重跑91旧尝试、不覆盖v4目录。随后真实V3和最终验收；本轮仅获取/首筛阶段完成，千图任务未完成。

## 2026-11-09 当前：统一来源图完成，新增12上肢左图入库，训练982／缺18

- 新增merge_pipeline_1k_sources.py，将214成功来源、旧来源分组、27检索关联对、21人工式助手来源链接及91签名标签审核合并。79有效标签得到75有效代表、4同源备用；已有51正式外部图全部保留。新source_isolation_v2在v3目录，旧v1不改，所有输入哈希绑定；同日Bitola观众图加入已有train-only cohort但保留不同主体组件。
- 独立compile_pipeline_1k_remaining.py读取v2/v3真实路径、签名、实际原图、来源元数据及修正叠图，按冻结rank补配额。新增12左侧源图/24题，正式train982/dev100/final200，共1282源图/2564题；训练upper/left232，其余三层各250。仍缺上肢左18，不以右侧备用或同源左侧替换代表凑配额。
- inputs SHA=524aa391ba8b3d1a8bdfa09555220ea7d131dba4e74893fb054e144a5de24d50；supervision SHA=c4a7719a98050c8c8ea6a8e0d5d02245a3e30ab9d44532b62662f1b75bffcadc。独立从NAS归档复算确认旧输入/标签/几何/分配/暴露逐条保持，旧observations完全不变；新模型输入字段白名单无答案或几何，仍human_review=null/evidence_verified=false。
- 编译run=20261108T184946Z_pengxingchen-91_pipeline_1k_remaining_compile，旧正式快照previous_formal.tar.gz SHA=1cd4ba9ef3fb143e760901ceda078041e4e1dc3835325238e54c5167273004a1。实际源码SHA和资源身份见snapshot.json及remaining_compile_independent_audit。再次运行编译器无新增且不改正式清单。主机pengxingchen-91，基点0fb27dd，分支research/visual-agent-rl-v1-20261024；无GPU/下载/训练进程，无关dirty保留。
- 页面1282接收/215排除/23旧备用，共1520卡；63外部图均浏览器实际加载、3386图片引用均存在、筛选通过，临时127.0.0.1服务已关闭。页面仍不含外部未接收候选，这些看来源审核库存；status中的candidate_sources等旧1165计数保留历史口径，不代表全部外部库存。
- 原工具当前有效2050题、过期14保留，待补514题；历史tool_verification的complete不代表当前完成。新路径V3入口仍待适配，不调用旧compile_reviews覆盖外部数据。新增来源合并边界测试和完整unittest见remaining_compile_tests.log。
- 下一：按冻结合法新来源队列补18张上肢左（原227队列已尝试完，75代表中未接收的12均右侧配额备用）→适配实际路径的V3，补514及后续新增题→完整页面/分布/来源/输入隔离/工具验收。数据千图目标未完成，不启动训练。

## 2026-11-09 当前：v3全54图去重检索与21来源关联核查完成，待合并来源图

- 新增独立audit_pipeline_1k_remaining_duplicates.py，复用原SIFT/几何匹配参数，核验5470历史＋160 v2＋54 v3共5684图哈希，54新图直图/镜像108查询，真实CPU检索245.654秒。历史runner未改；run=20261108T184118Z_pengxingchen-91_pipeline_1k_remaining_duplicates，pengxingchen-91 PID2926920已退出，tmux结束，无GPU/训练。
- 31候选关系实际查看4张成对接触表，30条为关联来源保守分组（去掉镜像重复后27对），1条为相同蓝色网球场/KIA广告背景匹配、主体服装和动作不同，不合并。没有确认同帧近重复；检索非穷尽，不能声称新图独立性已被证明。真实匹配/助手决定/源和清单SHA见remaining_duplicates_edges/reviews/audit，完整run留NAS。
- v3此前21个pending_source_relation已逐项与旧参考实际比较，并读取保存的拍摄日期/来源元数据：21关联组件链接，不等同21重复图或有效标签。实际查看6原对照表及1修订参考表；3初始参考配对（运动员/森林与麦田场景）改为更准确参考，初始记录保留。新决定在remaining_source_relations/source_adjudications.jsonl，human_review=null/evidence_verified=false。
- 这些关系尚未写入新的统一来源图，旧source_isolation_v1不覆盖最新19有效标签。下一合并历史分组、27检索关系及21来源链接，按冻结rank选择首个有效代表；没有合格代表的组仍可按原队列审核备用图，不能把source_hold一概作无效排除。
- 正式仍970/100/200，inputs SHA=1c680e8d435fffe25e1316fee8873f6da7624346d44aa105b06408f82b138269未变；缺上肢左30、490题V3待补。未将19待来源整合标签计入正式数量。源码基点adf80ed，任务分支research/visual-agent-rl-v1-20261024，无关dirty保留；完整测试见remaining_duplicates_tests.log。
- 下一更新版本化来源隔离及外部多批次编译，接收合格代表→按实际剩余左侧缺口补冻结合法新来源→真实V3补齐与最终页面/数据验收。本轮来源核查阶段完成，千图任务未完成。

## 2026-11-09 当前：剩16图逐张审核完成，新增13有效标签，进入来源整合

- v3的16张真实预标注图已全部实际查看原图、6张原始姿态接触表及4张修正叠图。13 verified（身体左11/右2）、3 excluded：commons_30928149手套被躯干遮挡，commons_136280508没有可见握琴颈动作，commons_152558530目标近处男子缺可靠右肩。没有借用旁人肩点或用预测手腕替代目标框。
- 新回执在pipeline_1k_sources_v3/review_batch01，包含原问题、配对题、选中真实人物姿态、目标/主体框、助手来源、逐张签名及seed20260920尾组抽检计划。草遮挡的踝点及画面外膝踝置空，原始raw保留。全部16实际助手复核；human_review=null/evidence_verified=false，13有效仍accepted=false/source_isolation_pending=true。
- 至此最近25预标注图标签全部完成：v2恢复6有效/3排除，v3新13有效/3排除，共19有效候选待来源整合。v2累计75标签审核/66有效/9排除，v3累计16标签审核/13有效/3排除；两批合计91审核/79有效/12排除。这不是79新增训练图，其中旧51已正式编译。v3另21来源关联候选尚待核验，不因初筛source_hold直接视为重复或无效。
- 正式仍train970/dev100/final200，缺上肢左30，490题真实V3待补；inputs与supervision SHA均独立核对未变。新增11左侧和恢复3左侧不能直接冲抵缺额，须依据来源组件冻结rank选择代表。原227来源已全部尝试，合格库存不足时继续按授权另冻合法来源。
- 主机pengxingchen-91、基点63b62d5、分支research/visual-agent-rl-v1-20261024；无GPU/下载/训练进程，无关dirty保留。原图/预标注记录/叠图及签名核验在review_batch01/integrity_audit，完整测试见remaining_source_screening/review_tests.log。
- 下一：v3全54图与既有图库近重复检查、21关联项来源核查，并把恢复6和新增13标签纳入版本化来源隔离→按冻结rank选代表并扩展多批次编译→新来源补剩余左侧→真实V3与最终验收。不重跑已经完成的25预标注或逐张标签审核；千图任务未完成。

## 2026-11-09 当前：恢复9图逐张复核完成，6有效标签／3排除

- 实际查看9张原图、局部细节及3张修正叠图，完成review_batch05：6 verified（身体左3/右3）、3 excluded。四题修正了球下方/球顶部、拉弦/持弓、后方人物弓误归前方的问题，原英文问题及修订理由全部保留。遮挡或双肩中线附近无法可靠判左右的3图排除；没有移动框强制分类，也未补造缺失关节。
- v2累计75张标签复核，66有效（左26/右40）、9排除。此为标签库存而非正式新增：恢复6图仍accepted=false/source_isolation_pending=true；同一张蕊场景和不丹射箭场景存在组件关联，不能全部作为独立来源入库。旧source_isolation_v1尚未纳入这6条决定，下一须版本化更新。
- 正式train970/dev100/final200不变，inputs SHA=1c680e8d435fffe25e1316fee8873f6da7624346d44aa105b06408f82b138269，仍缺上肢左30；490题真实V3待补。新回执human_review=null/evidence_verified=false，错误组9项全部助手复核并签名，不冒充人工确认。
- 本轮复用真实预标注，没有GPU/下载/训练进程。主机pengxingchen-91，源码基点cae68c9，分支research/visual-agent-rl-v1-20261024；无关dirty保留。原图/预测签名/几何和回执审计见review_batch05/integrity_audit.json，完整测试见recovered_source_preannotation/review_tests.log。
- 下一完成v3剩16逐张标签审核→更新新旧来源关系并按冻结rank选组件代表→补冻合法新来源填上肢左缺额→适配外部多批次编译与真实V3→完整数据验收。千图数据任务尚未完成，未启动训练。

## 2026-11-09 当前：16新候选＋9恢复候选真实预标注完成，25待逐张标签核验

- 复用已验收DINO/RTMW和外部路径适配入口，在一张实际空闲GPU上顺序运行v3的16盲题及v2恢复9盲题。25记录全部ok且各有真实pose，共117人物候选（71+46）；没有新训练。ok不是标签接收，accepted=0/evidence_verified=false，机器预测不作为独立证据。
- run分别为20261108T182312Z_pengxingchen-91_pipeline_1k_remaining_preannotation和20261108T182357Z_pengxingchen-91_pipeline_1k_recovered_preannotation；主机pengxingchen-91，PID2924575/2924820均已退出，指定实际使用GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2已释放。输入/模型/包/阈值/原runner及路径适配SHA均在run和紧凑preannotation_run/path_adapter记录。
- 逐条核对packet与真实raw的ID/原图SHA/记录数及非gold标记，压缩raw回解一致。16批raw SHA=60bc2732ed4edf8c64de03339a39905b703cd9278871d748c5efd03ee5c5e66f；9批raw SHA=7030e8860f84e85cad72e51cf1865e6a705a1258997eda85acc03f4101f247f0。压缩结果、核验及实际查看9张原图/姿态接触表SHA见remaining_source_screening和recovered_source_preannotation。
- 预览发现须优先核查的语义/几何问题，已保存preliminary_visual_flags而非假装审核完成：沙滩吉他图握琴颈动作可能不存在；米色射箭人物高举物未必是弓；球架旁张蕊图underneath限定可能不成立；投手手套遮挡、多人选人及肩部缺失等。后续依据原图细节修订题目时保留原题，无法解决则排除；不得把模型手腕点充当可见手框。
- v3原54首筛状态仍16待标签/17排除/21来源待核查；v2恢复9也仍待标签，涉及6组件，不能全部作为独立新增来源。正式970/100/200，缺上肢左30，490题正式V3待补。先完成这25逐张标签，再来源核验和编译，不重复计算已完成预标注。
- 本轮源码基点cd055aa，分支research/visual-agent-rl-v1-20261024，无关dirty保留；完整测试见recovered_source_preannotation/tests.log。下一逐张核验25图的主体/目标/双肩与身体侧别，扩查错误组并签回执→新旧来源关系→按左侧缺口补另冻合法来源（原227队列已耗尽）→适配多外部批次编译及V3，最后全量验收。千图目标未完成。

## 2026-11-09 当前：冻结剩余58项已获取与首筛，16新图待真实预标注

- 原227队列中未尝试58项按冻结rank170—227执行，新目录pipeline_1k_sources_v3，复用旧下载器的受限域名/大小/超时实现，不重试前169项；54成功、4失败（实际尺寸与API缩略图尺寸不符），完整失败和文件保留。旧v2下载清单SHA未变，原队列现227全尝试，214成功/13失败，不能再称还有58未用。
- 54实际原图逐张核对SHA、解码尺寸、原始revision SHA1、保存的许可/作者和元数据哈希，无跨v2字节重复。7张接触表实际查看完成首筛：16ready_for_machine_preannotation、17excluded_validity、21pending_source_relation。16盲题不含答案/侧别标签；这是预标注队列，不是16有效标签。关联项不因标题相似直接判重复，后续须来源复核。
- 首筛/盲题/查看图片SHA在artifacts/pipeline_1k_v1/remaining_source_screening；许可与来源原始记录在v3/frozen_candidates及逐项API metadata。排除包括器材、远景手部不足、多个动作曝光图版、肩部截断/归属不清等，实际逐项理由保留。没有用工具成功或答题成绩选样本，evidence_verified=false/human_review=null。
- 获取run_id=20261108T181422Z_pengxingchen-91_pipeline_1k_remaining_sources，tmux pipeline-1k-remaining-sources、主机pengxingchen-91 PID2923562已正常退出，最后COMPLETE58，无GPU/训练/等待器。源码基点920de78，下载源码快照在v3/runner_source.py，完整测试见remaining_sources_tests.log，独立审计remaining_sources_audit.json。
- 正式仍970/100/200，上肢左缺30，490题V3待补，inputs SHA仍1c680e8d435fffe25e1316fee8873f6da7624346d44aa105b06408f82b138269。16新候选和此前恢复9图均未真实预标注/最终标签接收，不能当补齐缺额。原来源队列已耗尽，后续若合格左侧不足，按已有授权另冻合法新来源队列，不挪评价图或改侧别凑数。
- 下一先对v3的16盲题在实际空闲单GPU真实预标注，再逐张复核并处理来源关系；同时完成v2恢复9图/6组件的有效性及标签任务。随后补新来源缺额、扩展外部编译器支持v3（当前仅v2，不直接改旧资源清单）、新路径V3和最终验收。本轮数据获取/首筛阶段结束，千图任务继续。

## 2026-11-09 当前：外部51图正式入库，训练970，剩30上肢左侧

- 新增独立compile_pipeline_1k_external.py，复核来源隔离、组审核回执签名、实际原图/查看图哈希、尺寸、双肩几何及左右标签，按冻结rank填训练配额。60有效标签去掉2同源备用后58代表，本轮入库左23/右28共51图；剩7右侧为配额外备用。原图保留新目录，不复制进旧图库。
- 正式train970/dev100/final200，共1270源图/2540题；训练上肢左220/右250、下肢左右各250，仅缺上肢左30。inputs SHA=1c680e8d435fffe25e1316fee8873f6da7624346d44aa105b06408f82b138269；supervision SHA=498f3b1d436714df8d809ee99c4553b9048886a586f7a6ad706213cc217f91fa。
- 编译前全部正式文件已NAS快照，run为20261108T180918Z_pengxingchen-91_pipeline_1k_external_compile；snapshot/实际源码SHA及独立审计在external_compile_*。独立从归档复算确认旧inputs/supervision/geometry/allocation/exposure逐条保留、旧observations完全不变。最终入口增加metadata哈希预检，实际首次源码另存run/source.py，不混淆两版本。
- 新external_resources.jsonl绑定51图的真实路径、来源页、许可元数据、标签回执签名、来源组件和cohort。同源/cohort限制保持train，模型输入字段白名单不含标签或几何。新human_review=null/evidence_verified=false，旧历史来源不改，independent_final仍false。
- 原工具当前有效2050题、过期14条原文保留，待补490题（原388+新102）。旧tool_verification的complete不代表当前完成。旧pipeline_1k tools_run/report对外部路径有旧库假设，不能直接运行；不得调用旧compile_reviews覆盖外部新增。下次工具入口必须读取实际输入image路径，仅以原图和当前问题调用V3。
- 页面已复用刷新，1270接收卡/215排除/23旧备用，总1508卡；新51图片浏览器全部实际加载、3374图片引用路径均存在、筛选通过，临时127.0.0.1服务已关闭。页面不含外部未接收候选，它们见来源review_inventory/隔离和审核资产，不能用页面计数概括全候选。371完整测试通过27.818秒，最终入口复跑无新增且清单不变。
- 主机pengxingchen-91、基点b57b282、任务分支research/visual-agent-rl-v1-20261024，本轮无GPU/训练/下载进程，无关dirty保留。下一审核恢复9图/6来源组件并按冻结未用58来源补不足左侧→新路径V3入口补全部490及后续新增题→完整页面/来源/配额验收。千图交付仍未完成。

## 2026-11-09 当前：43来源待审项已解决，58有效来源代表可编译

- 本轮实际查看73张相关来源图的10张接触表，逐项结合保存的作者/拍摄时间/来源页记录完成来源判定；43旧hold全部有新处置：34关联来源备用、7来源解决但仍需标签有效性复核、2撤回原关联假设后恢复标签审核。不是43张新接收，原首筛和标签回执不改。最新决策在external_source_review/resolved_queue.jsonl。
- Yvonne Li两图是2025年6月室外与7月31日室内，不以同人物当同照；射箭两图日期/服饰/主体场景不同，旧疑似关联撤回。吉他麦田立姿与森林坐姿分组件，但同拍摄日cohort限制同集合；同场演出的不同乐手不混成同一照片，演出cohort也限制同集合。明确相关连续动作组仍只留冻结顺序首个有效代表，不按模型表现选图。
- 新来源source_isolation_v1.json记录全部160来源的组件/别名、cohort及train限制，合并此前检索判定。60有效标签中commons_133540502（同一标枪运动员赛事系列）与commons_14721635（同一发球系列）转关联备用，剩58有效代表：上肢左23/右35，供后续编译；标签原始accepted=false和旧pending记录保留，新隔离文件为当前来源决策。
- 9待标签项为commons_73810613/73810612/73810615、71488185/71488226、174575669、133540352、63797320、176058050，涉及6组件，按冻结rank选择有效代表；须真实预标注/几何审核，不能将来源放行视为标签通过。
- 正式仍train919/dev100/final200，缺上肢左53/右28，最多可从本批58补51，至少仍缺左30；正式388题V3待补。73原图/10查看网格SHA、43完整覆盖、每相关组最多一个有效代表、旧正式输入和监督SHA不变已独立核验。完整测试见external_source_review/tests.log。
- 主机pengxingchen-91、源码基点ec0a5a3、任务分支research/visual-agent-rl-v1-20261024。本轮无GPU/下载/训练任务，无关dirty保留，evidence_verified=false/human_review=null。来源检查不是穷尽独立性证明。
- 下一直接实现并运行新来源编译/路径适配，将58候选按配额补位（不写旧图像库、不重编覆盖旧划分），再审核恢复队列及冻结未用58来源补不足左侧，最后补正式V3、页面与完整数据验收。千图目标未完成，不重复本轮43项来源审核。

## 2026-11-09 当前：新来源全库检索与46条关系视觉复核完成

- 已对旧5470图＋新160图共5630实际文件核对SHA，新160图以原向/镜像执行320次检索；CPU运行260秒正常结束，pengxingchen-91 PID2920773已退出，无GPU/训练/等待器。run：artifacts/runs/20261108T175255Z_pengxingchen-91_pipeline_1k_external_duplicates。
- 实际查看6张接触表，46边逐对保存助手判定：3条近重复检索边（其中镜像插图同一对重复检出，故仅2对不同近重复关系）、39条保守关联来源、4条背景广告误匹配；共40对不同关联关系、10个连通组。旧库方向检出的3条网球关系均为不同主体共享场地广告，未确认为重复；检索非穷尽，不能宣称已证明独立。
- 60有效标签中4图落在这些关联组，其中commons_14721635/commons_14721685同源，后续不能作为两个独立来源填配额。尚未应用新隔离或修改正式清单。43首筛来源关联候选的元数据队列已整理，仍需结合日期/赛事/原图解决检索未覆盖关系；不把本轮46边复核等同全部来源审完。
- 正式仍train919/dev100/final200，训练缺上肢左53/右28；新标签60有效/6排除，accepted=false，human_review=null/evidence_verified=false保持。原正式388题V3待补，未运行新训练。
- 新入口scripts/annotation/audit_pipeline_1k_external_duplicates.py复用已验收几何匹配；源基点531ae2b，完整369测试通过（22.274秒）。compact边、逐对理由、查看SHA、来源待审队列、终态与资源绑定在artifacts/pipeline_1k_v1/external_*；原run及旧记录不改，无关dirty保留。
- 下一：解决43来源元数据关系并形成新来源隔离清单→适配独立编译入口和新图片路径，按冻结顺序补位→按冻结未用58队列继续获取/审核不足上肢→补V3和页面、全量验收。千图交付未完成，本节点仅完成检索与其候选边复核。

## 2026-11-09 当前：66新来源预标注全部完成逐张标签审核，60有效/6排除

- 第四批13张实际查看5张原图/真实姿态网格、4张修正叠图、棒球手套和羽毛球持拍手两张细节，11有效（身体左4/右7）、2排除。commons_2678645进攻者/守门员姿态混合且缺可靠左肩；commons_15355964高举手框中心在双肩中线容差内，画面左右不能明确，保留候选框和真实delta/tolerance，不移动框制造答案。
- commons_155198611下肢被长椅/衣物遮挡，预测髋膝踝落在遮挡区域，置空并保留原始预测；上肢目标与双肩参考独立核验。commons_118202501手套、commons_96160641持拍手另看原图细节确认，未依据文件名或旧答案确定侧别。回执/抽检/签名/几何核验在review_batch04，human_review=null/evidence_verified=false。
- 66进入真实预标注的新图现已全部逐张标签审完：60有效（上肢左23/右37）、6排除。另51首筛有效性排除、43来源关联候选待处理，总160成功图身份不重复；review_inventory.json是标签库存，不是正式清单。全部60有效仍accepted=false/source_isolation_pending=true。
- 正式仍train919/dev100/final200，训练缺上肢左53/右28。即使这60图全部通过来源核验，按配额最多补左23/右28=51，仍至少缺左30；来源隔离还可能扩大缺口。不能把60有效标签或160下载图当千图目标已完成。388题正式V3待补。
- 本轮原始run均复用，未启动GPU/下载/训练。源码基点eefbdd6、主机pengxingchen-91、任务分支research/visual-agent-rl-v1-20261024，无关dirty保留。完整测试见source_screening_04/review_tests.log，真实查看图SHA见pose_review_resources。
- 下一优先：处理43关联候选、核查新图与旧5470图库及新图内部关系→将通过来源核验的有效图接入版本化编译入口（新图路径不写入旧库）并补位→按原冻结未用58队列补不足上肢来源并审核→补全正式V3、页面、数据验收。标注审核阶段完成不等于千图数据交付完成。

## 2026-11-09 第三批标签节点：17张审核完成，累计49有效，13待审核

- 复用第三批真实预标注，实际查看6张原图/姿态网格、5张修正叠图及1张再次修订图，完成15有效（身体左7/右8）、2排除。commons_174575666缺可靠左肩、commons_4670943多人射箭重叠且目标缺可靠右肩，无法形成双肩参考，不补造关节。
- commons_54563912原主体框包含下方防守者，已根据原图收紧到跃起白衣1号主体，原框单独保留；commons_86495460左肘遮挡、预测落在琴体，置空并保留原始预测。框修订后重新计算画面标签并核验，身份/原图/预测原文签名和图像资源SHA通过；回执见pipeline_1k_sources_v2/review_batch03。
- 66真实预标注新图中，前三批53已逐张审：49有效（左19/右30）、4排除；第四批13仍待审核。49有效全保留accepted=false/source_isolation_pending=true，尚未正式编译。43来源关联候选待核查，51首筛有效性排除保持；来源审核不能用模型答题效果选样本。
- 正式仍train919/dev100/final200，训练缺上肢左53/右28，388题真实V3待补。human_review=null、evidence_verified=false；seed20260920尾组计划及全组实际助手审核签名已保存。完整测试见source_screening_03/review_tests.log，图片及哈希见pose_review_resources。
- 本轮基点221623a、主机pengxingchen-91、任务分支research/visual-agent-rl-v1-20261024；未运行下载、GPU或训练进程，无关dirty保留。下一完成第四批13标签→处理来源关联和全库去重→按冻结剩余队列补缺→编译和V3全量验收。千图任务未完成。

## 2026-11-09 第二批标签节点：14张复核完成，累计34有效，30待标签复核

- 复用第二批真实预标注，不重跑模型；逐张查看5张原图/姿态网格、4例局部细节和4张修正叠图，完成14 verified（身体左3/右11），无新增排除。手框按可见手部人工式助手绘制，身体侧别沿原图肢体连接核验；没有凭姿态模型标签直接接收，也没有伪造人工审核。回执在pipeline_1k_sources_v2/review_batch02。
- 共66新来源已真实预标注，其中前两批36张已逐张审核：34有效（左12/右22）、2排除；第三/四批30张仍待标签审核。34有效仍accepted=false、source_isolation_pending=true，未计正式训练。43关联候选尚需分组核查，51首筛有效性排除保持。
- 第二批14的原图SHA、预测原文签名、查看资源SHA、目标框边界及画面标签几何核验通过；seed20260920尾组抽检计划保留，并实际全14张助手复核。human_review=null、evidence_verified=false；原始预测/问题保留。完整测试见source_screening_02/review_tests.log，图片资源SHA见pose_review_resources。
- 正式仍train919/dev100/final200，训练上肢缺左53/右28，388题正式V3待补。本轮无GPU/下载/训练进程，主机pengxingchen-91、基点19d3cf8、分支research/visual-agent-rl-v1-20261024，无关dirty保留。
- 下一：继续第三/四批30图标签审核，处理43关联候选和新旧库去重，再按冻结剩余队列补不足来源；完成来源核验后编译配额、补真实V3和全量验收。不把34有效候选误记为已增加34训练图。

## 2026-11-09 筛查节点：160新图首轮筛查完成，新增44张真实预标注完成

- 本轮按冻结下载顺序完成余下120图筛查，实际查看21张接触表：44可预标注、38有效性排除、38来源关联待核验。全部160图累计66进入预标注、51有效性排除、43关联待核验。关联状态不是重复已证实或永久拒收，尤其同人物不同场景需进一步分组；不能把模糊的来源关系当已验证结论。逐项理由/图片SHA/查看网格在source_screening_02/03/04。
- 三批新增真实DINO/RTMW预标注顺序运行14/17/13图，全部44条ok且均有真实pose，182人物候选；这不是44张标签已接受。输入只含原图与当前英文问题，不含身体/画面答案；盲包校验、原图SHA、逐条ID、原始输出SHA和压缩原文核验通过，见各批preannotation_audit。历史runner和环境未改。
- 新run分别为20261108T173331Z、20261108T173439Z、20261108T173831Z，主机pengxingchen-91，后缀_pipeline_1k_external_preannotation02/03/04；三批在单张空闲卡上顺序执行，均终态complete、进程已退出，未留等待器。完整run留NAS，压缩raw、配置/资源映射/launch在各筛查目录。未运行SFT/RL。
- 正式数据仍train919/dev100/final200，训练缺上肢左53/右28。首批20有效回执仍待来源隔离；新增44尚待逐张姿态/原图/目标框/侧别复核，不能当训练增量。human_review=null、evidence_verified=false保持。新来源66预标注也不足以直接填81缺口，来源处理和标签复核后按冻结剩余队列继续补充。
- 完整unittest见source_screening_04/tests.log；本轮源码基点fb1940f，任务分支research/visual-agent-rl-v1-20261024，无关dirty保留。默认python缺PIL的首次网格命令在写文件前失败，随后使用已验证任务环境完成，没有安装/升级依赖。
- 下一：逐张复核新增44真实姿态及标签→处理43关联候选与旧5470图/新图近重复→按原冻结队列补不足来源→编译配额、补全部正式V3和页面/数据验收。不要重复运行已完成的三个预标注批次。

## 2026-11-09 首批标签节点：160新图获取核验完成，首22张标签复核20有效/2排除

- 标准源图获取已结束并退出：冻结227队列、尝试169、成功160、失败9；9次均为实际尺寸与API缩略图元数据不一致，保留文件及失败原因，不纳入成功清单。160张逐图SHA/解码尺寸、API元数据SHA与原始版本SHA1/作者许可关联核验通过，见source_download_audit。原分辨率5成功/12限流记录另行保留，不重复计图。PID2915474及tmux已退出，无下载等待器。
- 在首40图有效性筛查中进入真实预标注的22张，本轮实际查看6张姿态网格、4例细节裁切及6张修正叠图，形成20 verified、2 excluded回执：身体左9/右11。注意这不是新增已接收训练20图；source_isolation_pending=true、accepted=false，尚需与旧/新来源关联检查和正式编译。此前口头8/12统计已纠正，以保存回执为准。
- 两例排除：commons_30081754主体缺可靠右肩；commons_71488209主体小且侧身双肩预测重合，身体侧别不能可靠确认。commons_133537406错误落到旁人的非目标左腕置空，原始预测不变；commons_198637793把握麦克风的原问题改为握麦克风支架上部，保留原问题与修订说明。未补造关节点，不把姿态预测当独立人工证据。
- 新回执/两题/目标与主体框/真实姿态关联/签名抽检在data/annotations/pipeline_1k_sources_v2/review_batch01；组大小20及尾组、seed20260920，全部22张实际助手复核，human_review=null/evidence_verified=false。修正叠图和来源哈希见source_screening_01/pose_review_resources.json。当前正式数据仍train919/dev100/final200，缺上肢左53/右28，388题真实V3待运行。
- 本轮无新增模型推理，复用上一批22真实预标注；旧预标注PID2916121已退出。完整测试见source_screening_01/review_tests.log。主机pengxingchen-91、分支research/visual-agent-rl-v1-20261024，源基点d10b3a8；无关dirty保留。
- 下一：其余120成功下载图按冻结顺序有效性/关联来源筛查，真实预标注与逐图标签复核；并完成新图与全5470旧图及新图之间近重复核验。之后才能将通过标签和来源核验的样本编译入配额、补缺与正式V3。160下载图不等于81缺口已补满。

## 2026-11-09 首批筛查节点：首批40张筛查与22张真实预标注完成，下载仍在运行

- 在冻结Commons队列成功下载的前40图上实际查看5张接触表：22张进入机器预标注，13张因头像/器材/绘画/模糊/过小或目标不明确排除，5张与首批击剑场景疑似相关先隔离。逐项理由、图片SHA及输入见source_screening_01；这仅为有效性筛查，不是左右/几何标签验收。accepted=0，保留助手来源human_review=null/evidence_verified=false。
- 新增路径适配入口preannotate_pipeline_1k_external.py，不修改旧冻结runner。输入为独立新图目录及22题盲包，启动前逐图SHA核验；只改运行时图片根路径，未用旧答案、文件名语义或配对标签。实际DINO/RTMW于GPU UUID GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2运行，22/22记录ok且均有pose，103人物候选。未运行SFT/RL。
- run=artifacts/runs/20261108T171802Z_pengxingchen-91_pipeline_1k_external_preannotation01，pengxingchen-91 PID2916121已退出、显存释放；原始预测SHA404ac5fb088d93910aa9eee01625b4f0c323497aa32907bee41a9ce982a44304。逐条输入身份和gzip解压原文一致核验通过；原始run仅NAS，压缩raw/配置/适配器身份在source_screening_01。369完整测试通过（21.818秒）。
- 原Commons下载tmux pipeline-1k-source-thumbnails仍在pengxingchen-91 PID2915474运行，最近实际检查120成功；该数字是观察快照，终态以data/annotations/pipeline_1k_sources_v2/summary.json为准。不能因本轮预标注完成而重启下载。未生成全部资产交付，正式训练仍919图，缺上肢左53/右28。
- 下一：确认下载真实终态并核验全部文件/许可→继续剩余图有效性和来源关联筛查→对已完成22图选择实际人物pose、逐张核验框/侧别/双肩几何、形成配对题→复用预标注处理其余候选→跨旧/新库近重复检查、编译补位与正式V3。不能用22个ok当作22个已接受新标签。

## 2026-11-09 获取节点：合法新来源队列已冻结，标准图片获取运行中

- NAS资源清点未发现新增可直接复用的人体关键点图库；按授权从Commons获取新来源。十个固定动作主题返回227个通过逐图许可/作者/格式/尺寸筛选的候选，pageID去重后seed20260920冻结顺序，元数据及原始API响应见data/annotations/pipeline_1k_sources_v1。尚未标注，accepted=0；不得计为训练图。
- 原分辨率下载实际5成功/12次429后，核对本机PID2915148命令并停止，旧原图、失败与原协议完整保留。服务器建议标准缩略图；依据官方Common_thumbnail_sizes采用960像素未标记源图，独立v2目录，不冒充原分辨率、不覆盖旧失败。
- 现有tmux pipeline-1k-source-thumbnails在pengxingchen-91运行，PID2915474；本次检查42成功/3失败，最终数量必须读取v2/summary.json。它逐图校验原始版本SHA1及下载尺寸/实际SHA256，间隔2秒，遇429自动停止，不留重试等待器。来源页、作者、许可及原始版本仍绑定冻结v1元数据。新图片完整文件仅NAS。
- 实际查看前12图：存在可用动作图，也有头像、器材、绘画及远景；不能把关键词命中当有效标注。4/6/12击剑图同场景风险待审。记录source_thumbnail_smoke.json，accepted仍0，助手来源、human_review=null、evidence_verified=false。
- 两个新增获取入口及许可/主机校验测试、369完整unittest通过（source_thumbnails_tests.log）。本轮没有启动模型训练、预标注或GPU任务。原正式集仍919/100/200、上肢缺左53/右28、388题V3待运行。
- 下一：先检查该实际进程/tmux/summary终态，不因观察超时重启；获取结束后核验全部文件和许可、剔除明显无效与关联来源，冻结审核批次，适配现有预标注读取新目录并真实运行，然后逐图复核、合并配额和V3。下载160是候选上限，不是验收数量；若不足按原冻结队列续接，保留失败。

## 2026-11-09 隔离节点：已应用关联来源隔离，919训练图，缺81上肢

- 已逐对归类64条局部几何候选：14条保守关联来源边、50条未判近重复（多为不同主体共享水印/广告/场地）；14边形成13组，完整助手判定见duplicates_adjudication_v1。补看1673/1700、1668/1777、1797/1758原图，1668/1777按同服饰人物场景保守关联；判定不冒充人工或完全同照证据。
- source_isolation.json显式记录分组、保留与排除；关联历史评价的整组不进入当前清单，其余组只保留一个有效来源，优先现有final/dev/train，随后冻结候选顺序。不修改原审核回执或历史标签。
- 已保存完整旧正式文件NAS快照isolation_snapshot，并运行独立compile_pipeline_1k_isolation入口：移除9张已接收图，补5张备用图；正式train919/dev100/final200，共1219源图/2438题。训练上肢左197/右222、下肢左右各250，缺上肢左53/右28，共81。保留样本划分不变；相同图片的source_group可更新为关联组ID。剩余23有效候选未接收。
- isolation_integrity_audit核验保留题目/标签/划分、关联历史评价组件为空、每组最多一图、隔离ID不在输入、再次编译结果幂等。原2064工具记录未删，当前2050条身份有效、14条已过期保留历史，388题待正式V3；不将旧tool_verification的complete当本轮工具完成。
- 页面更新为1219接收、215排除/来源隔离、23已审未接收、0待审；老复用训练中的1张被隔离，不在新候选packet，页面总1457卡。验收见browser_isolation及isolation_tests。全部来源仍evidence_verified=false，independent_final=false；近重复检索非穷尽，公开来源信息不足的限制保留。
- 主机pengxingchen-91、任务分支research/visual-agent-rl-v1-20261024，源基点72086ef。无GPU/训练/等待器，无关dirty保留。下一：按实际缺口合法获取新的上肢来源→冻结新队列、真实预标注和逐图复核→检查与现有/历史来源近重复→补正式V3→全量验收。千图目标未完成，禁止把1219总图当作1000训练图已完成。

## 2026-11-09 检索节点：全库裁切/镜像检索完成，发现关联来源，尚未执行隔离

- 本轮新增独立局部特征审计入口audit_pipeline_1k_duplicates.py；对5470全库原图逐张核对SHA，当前1223接收+29有效备用共1252源图作2504次原向/镜像检索，SIFT候选经比例匹配、唯一对应及RANSAC核验得到64条关系。纯CPU，无训练/GPU使用；365完整测试通过（31.746秒）。检索不是穷尽重复证明，不能自动把几何匹配当同图。
- 实际查看8张接触表，已保存13条需要优先处理的助手初审关系；其余候选仍需逐条归类，常见误匹配来自水印、广告及场地背景。见duplicates_scan_edges、duplicates_preliminary_review、duplicates_scan_resources。human_review=null、evidence_verified=false；未修改原审核标签或正式划分。
- 重要发现：1797/1758水球、0450/0204棒球、1766/1812水球涉及当前训练/最终评价跨集合；1971/1973曲棍球、1732/1658滑冰、0661/0902及0393客厅、1053/0686电话、1130/1129速滑、备用0348/0806网球涉及历史评价关联来源。数字均为文件名后缀，具体身份见边记录；这是待处置关联风险，不宣称每对为完全相同照片。
- 因此当前train923/dev100/final200只是隔离前清单，尚不可用于训练或作为最终验收数量；需要先隔离不能确认跨集合关系并按冻结顺序补位，缺口可能超过77。原清单与所有工具记录保持，本轮不运行新V3以免为将排除样本重复计算。
- run为artifacts/runs/20261108T164929Z_pengxingchen-91_pipeline_1k_duplicates；主机pengxingchen-91，PID2909984已终止、tmux任务退出，实际COMPLETE64。源码SHA、输入/回执/全库哈希见run/config及duplicates_scan_summary；源基点cafa3f2，当前任务分支不变，无关dirty保留。
- 下一：逐对确认64关系→生成显式隔离/同源分组清单（不覆盖历史）并编译补位→重新统计真实缺口→合法新来源补齐→正式V3与完整验收。千图总目标仍未完成。以下保留此前编译节点，不视为已完成隔离。

## 2026-11-09 编译节点：全量审核已编译，923训练图，仍缺77上肢

- 本轮完成全1165候选审核后的正式编译：train923/dev100/final200，共1223图/2446题。训练四层上肢左197/右226、下肢左250/右250；开发各25、最终各50。剩余训练上肢左53/右24，配额之外29有效下肢图保留备用。全局近重复审查尚未完成，因此这不是最终验收数量。
- 与63935af相比新增191训练图/382题，原2064题、标签及开发/最终评价划分逐条不变；930新接收源图绑定真实审核签名，1223本地source_group及精确图像哈希唯一。核验见compile_1165_audit、distribution_1165；跨裁切/镜像重复仍需另行处理。历史暴露、human_review=null、evidence_verified=false和independent_final=false保持。
- 编译前所有正式文件保存到带UTC/主机名的NAS precompile.tar.gz，逐文件及归档SHA见compile_1165_snapshot。原工具2064记录未修改；其中1512可用/552不可用，新增382题未运行V3。tool_verification绑定的是旧输入SHA，当前覆盖以verification.json及distribution_1165为准，不能将历史complete视为2446题完成。
- 页面已刷新为1223接收、206排除、29已审未接收、0未审；浏览器检查和全量测试见browser_1165及compile_1165_tests.log。本轮未启动模型训练或工具计算。
- 本轮分支research/visual-agent-rl-v1-20261024、源码基点63935af，主机pengxingchen-91；无关dirty保留。下一：全局裁切/镜像近重复审查→补合法新来源至少77上肢并复核→补正式V3→完整数据验收。千图总目标仍未完成。以下保留上一审核节点证据。

## 2026-11-09 审核节点：1165张候选全部审核完成，220有效待编译

- 目标1000训练/100开发/200最终评价图，整体仍部分完成；不启动训练。逐张助手复核授权有效，human_review=null、evidence_verified=false。
- 全部1165张候选逐张审核完成，959有效、206排除。最后1141—1165共20有效、5排除；已查看原图、细节和五张修正叠图。1145目标脚边界不清、1152缺双髋锚点、1153脚被浪板遮挡、1156目标与参考中线几何歧义、1161目标脚被裁切，均不接收。四例预标注未完成的清晰样本恢复真实姿态输出并保留来源；不补造关节。
- 前1140回执快照保留review_revisions/group57_*。全量回执签名、图像及提案哈希、真实姿态来源、框及关键点几何核验通过，见assistant_review_audit_1165；修正叠图实际查看证据见group58/59_corrected_overlays。完整测试结果见assistant_review_1165_tests.log。
- 前900已编译：train732/dev100/final200，共1032源图/2064题，正式训练仍缺268。另220有效回执尚未编译；不能算工具已完成，也不能把所有有效候选都填入超额类别。
- review_inventory_1165：新增上肢左199/右226、下肢左271/右263；旧可复用训练对应73/75/67/78。合计上肢左272/右301、下肢左338/右341，对各层325总配额，上肢缺左53/右24，下肢暂余左13/右16。扣配额后理论上最多1223图（train923/dev100/final200），这是编译与全局近重复检查前的库存估算，不是正式接收成绩。
- tools_group45已完成并退出：当前正式2064题1512ok/552unavailable、1478actual/586cache_replay，原文与输入身份核验通过，见tools_group45_completed、tools_group45_raw_audit；run为artifacts/runs/20261108T151739208725Z_pengxingchen-91_pipeline_1k_v3。仅覆盖前900编译清单；后续新增问题须补真实V3。本轮没有启动GPU或训练任务。
- 现有页面仍对应前900编译及前1060审核快照，browser_tools_group45保留；需在下轮编译后刷新。826/819同照不同裁切已排除826，但全局裁切/镜像近重复审查未完成。independent_final=false；历史评价来源不转训练，600原test保护。
- 分支research/visual-agent-rl-v1-20261024，本轮源基点7a0d557，主机pengxingchen-91，NAS CIFS；无关dirty保留。上一提交远端SHA已确认一致。下一：编译全量有效回执并保存旧快照→全局近重复审查及合法新来源补至少77上肢→正式V3及全量验收。千图任务尚未完成。

## 2026-11-08 千图扩充进行中：预标注完成，标签未接收

- 用户授权1000训练/100开发/200最终评价图；只处理数据、不训练。正式目录data/annotations/pipeline_1k_v1，报告[pipeline_1k](pipeline_1k_v1_report.md)。
- 历史split与cohort隔离后复用293训练图/586题；1165张未用于上述历史开发的候选已核验像素、冻结、全部完成真实DINO/RTMW预标注。新接收0，仍缺707训练、100开发、200评价图；候选不等于训练资产完成。
- 586条复用真实V3记录中400ok/186unavailable；新候选仅预标注，未运行正式问题V3。所有predictions已压缩并逐字核验，来源见artifacts/pipeline_1k_v1/compact_manifest.json。
- 基础模型语义smoke第一版目标指称丢失，已保留失败；第二版8题看图发现至少4个身体侧别错误。首组20张完整审核材料已生成（17待视觉审核、3未解决），入口artifacts/pipeline_1k_v1/group01_review.html。当前规则要求错误组整组人工复核，已询问是否明确改为Codex逐张视觉复核并保留助手来源；未获答复不能伪造组通过。
- 主机pengxingchen-91、任务分支research/visual-agent-rl-v1-20261024，源基点bbd17c7与各run脚本快照。预标注及首组语义/渲染进程均已退出，GPU已释放；曾在tmux单卡执行，run身份见对应launch。旧无关dirty保留。没有训练或GPU等待器。
- 最终361完整测试通过（27.539秒）；库存页1458卡/3筛选及首组20卡/40图/3筛选通过，浏览器临时服务已关闭。两次清点错误与语义失败不覆写。下一：根据实际审核要求完成首组核验及剩余标注，再按配额接收/补来源，最后正式V3与完整交付；当前是部分完成。


## 2026-11-08 当前终态：全部完成，观察到平均RL增益，稳定性未证实

- 原v2完整负结果保留；替代answer_refinement_v1六训练、重载、2160回答现场复评及验收全部完成。详见[综合分析](answer_refinement_v1_analysis.md)、[完整结果](answer_refinement_v1_report.md)。
- R模式RL均值65.33/72题、29.33/36对；W及匹配追加SFT均64.33/28.33；Init63/27。observed_gain=true，但相对W仅1/3种子严格提高，repeatable_development_gain=false，区间包含零。72题适应性重复开发且右侧偏斜，不宣称独立泛化。
- 独立审计9008前向/637输入通过；357完整测试通过（21.357秒）。累计19.335 GPU小时；主机pengxingchen-91确认本轮controller/worker/tmux均已退出，无GPU进程或等待器。页面与交付核验见 artifacts/answer_refinement_v1/delivery.json。
- 当前run `artifacts/runs/20261108T014755Z_pengxingchen-91_answer_refinement_v1`，训练源码51e793d及协议源码快照；分支research/visual-agent-rl-v1-20261024。完整权重和图像保留NAS，紧凑证据进Git；资源路径/哈希见resource_index.json和compact_manifest.json。
- 本阶段停止，不继续搜索；长期稳定逐阶段增益仍未证明，身体身份绑定第二阶段保留未启动。不改动原reward/answer_bandit_v2交付日志等其他dirty文件。以下日期条目仅保留历史状态，不能视为仍在运行。

## 2026-11-08 原v2验收完成：未达RL增益标准，进入已授权替代方法

- 原72题现场终评完整完成，1512回答、30真实请求/81组件、23可用/7不可用、零缓存。Init R63题/27对；RL三种子62/27、63/27、64/28（均值63/27.33）；SFT65/29、62/26、66/30（均值64.33/28.33）。RL平均未超过SFT，positive_seeds=0、observed_gain=false，不能把dev三种子增益包装为终评增益。完整报告见answer_bandit_v2_recovery_report.md。
- 新版交付审计按真实路径解决本地/NAS别名索引错误，55936前向/637种输入、所有保存权重及完整成绩通过，287.160秒；原阶段354测试通过，页面72卡/59图/4筛选通过。原冻结逻辑与失败日志不改，完整NAS归档517文件逐一SHA核对。
- 原GPU累计60650.290517秒（16.8473 GPU小时），补评/终评worker均结束，CPU审计退出。原本地run与NAS归档映射见artifacts/answer_bandit_v2_recovery/nas_archive.json，紧凑raw/结果/源码身份Git。
- 用户已授权未达预期时尝试替代方法。现冻结[answer_refinement_v1](answer_refinement_v1_protocol.md)：以已验收SFT三个checkpoint为W起点，同起点追加一轮RL或SFT，各408题/102步、固定LR1e-5/KL0.02，无搜索；新种子20261124/25/26。354旧测试+3新增测试共357通过。准备及冻结已完成，已于2026-11-08 UTC01:47:55在tmux启动真实warm-start smoke；controller 2784113，run `/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261108T014755Z_pengxingchen-91_answer_refinement_v1`，源码51e793d。真实smoke和独立重载均已通过：RL/SFT L1变化6.7405/7.5354，RL1个奖励方差题组，两组重载误差0；正式六训练及独立重载已全部完成，重载误差均0；开发RL为85/35、89/38、87/37，追加SFT为87/37、87/36、86/36（题/对），未用于选择配置。十模型已冻结，endpoint worker PID2790989执行2160回答现场复评，最终结果尚未完成。
- 继续累计原24 GPU小时预算。72题已被查看，后续评价明确为适应性重复开发，不能再称未见测试；不降低成功规则、不挑最佳种子。下一：真实warm-start smoke/reload→六训练/开发报告→冻结→统一真实D/R/RO→审计、报告、判断是否达到预期。


## 2026-11-08 验收恢复已启动：单卡补评，随后原72题终评

- 当前四卡空闲，已在pengxingchen-91通过tmux启动，只用一张空卡。controller PID2781421，补评worker PID2781519，GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2；实时状态以artifacts/answer_bandit_v2_recovery/launch.json所指controller.json为准。
- 首次NAS运行在建立只读历史符号链接时报CIFS不支持，模型未加载、GPU预算消耗0；原失败目录和日志保留在preflight_nas_symlink_failure。改用本地独立run `/root/.cache/spatialframe/answer_bandit_v2_recovery_runs/20261108T011823Z_pengxingchen-91_answer_bandit_v2_recovery`，历史权重/记录仍只读NAS；交付时归档新增实际输出到NAS。
- 源码8be11d1；既有恢复协议、选型、样本及算法未修改。仅重跑第三个RL完整开发评价与独立重载，全部六模型冻结后启动原72题终评；随后自动报告、独立审计与完整测试。
- 第三个RL补评已完成：90/104题、39/52完整源图对，独立重载概率误差0。三个RL开发成绩为91/40、91/40、90/39，均超过Init87/37和匹配SFT；这是开发结果，未当作终评增益。六模型已冻结，endpoint worker PID2781933正启动原72题现场评价。
- 已完成CPU审计及354测试仍有效，最终验收尚未完成。累计预算含旧59570.071349 GPU秒，总上限86400；不重训、不补搜第六候选、不以未完成结果定论。


## 2026-11-07 验收续接：CPU审计通过、续接协议冻结，等待空闲GPU

- 用户授权继续现有验收并据最终结果决定后续方法。先保留当前选择、六个已训练模型和全部失败；不重训、不补搜第六候选，不降低增益标准。
- pengxingchen-91上旧controller/训练/评价均结束。四张GPU当前被其他计算占用，本任务未启动GPU或等待器；剩余原预算7.452758 GPU小时。
- 新版本scripts/audit_answer_bandit_v2_recovery.py兼容固定Init的旧训练元数据，仅使用协议绑定Init哈希；新epoch仍严格读取训练哈希。旧冻结脚本/协议不改。兼容/终评隔离检查及354项完整测试通过（22.777秒）；CPU独立审计已通过并退出（原PID2771490），54316条前向/512种输入，耗时429.215秒，概率最大误差9.84e-7、损失最大误差2.37e-7。真实状态见artifacts/answer_bandit_v2/recovery_status.json，结果见recovery_audit_console.log。
- 续接入口已实现：`python -m mirrorframe.answer_bandit_v2_recovery prepare`在旧审计通过后冻结；`run --output 新UTC_host目录`只补评并终评；`report --output 同run`生成独立恢复报告。现场代码只适配评价记录路径，累计原预算，不覆盖旧失败。恢复prepare已完成，协议位于artifacts/answer_bandit_v2_recovery/recovery_protocol.json；实际run入口返回not_started_no_free_gpu，未创建新run、未占卡、无等待器。下次空卡后在tmux新UTC_host目录启动，科学配置与选型不变。
- 下一：完成CPU核验→空卡时新目录补repeat_RL_20261122完整评价及重载→全部冻结后原72题现场终评→综合验收。新增GPU成本须与旧59570.071349秒相加，不重置24小时预算。


## 2026-11-07 回答RL v2：部分完成或验收失败，保留证据

用户授权固定路由、全408题RL/SFT六候选各3轮、独立三种子复验、一次72题现场终评，总24 GPU小时。当前计算终态 `partial`；GPU墙钟合计 16.547小时。controller已退出，无本任务worker或GPU等待器；不自动追加实验。

- 工作区 `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024，主机pengxingchen-91；源码依据protocol.sources及各snapshot，当前交付前提交be7ac3aaad96d56727c5e5114ed3ae7fd3d5febf。
- 唯一run `/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261107T074240Z_pengxingchen-91_answer_bandit_v2`；完整adapter和图像/hidden/源码快照保留NAS；紧凑压缩raw与来源SHA、协议和报告Git。Init未替换；复验每组从Init独立初始化。
- 报告见[answer_bandit_v2_report](answer_bandit_v2_report.md)；开发选型见artifacts/answer_bandit_v2/selection.json；终评如完成见results/results.json与review.html。未完整终评不报告部分准确率。
- 科学结论：观察到增益=未完整评价，可重复开发增益=未完整评价，区间更强支持=未完整评价。三类受限回答/固定路由、历史暴露及72题右侧偏斜保留，非独立泛化。
- 验收失败项：["independent audit failed; see audit_console.log"]。完整测试及独立概率/奖励/输入/权重/原始计数审计实际日志在artifacts/answer_bandit_v2。无收益不改门槛、不追分重训。
- Git推送及远端核验结果在本机git_handoff.json；保留原reward两项dirty和controls，未纳入本轮提交。


## 2026-11-07 回答RL v2真实smoke通过，正式初筛运行中

用户已授权[固定路由扩大回答RL方案](answer_bandit_v2_protocol.md)：408训练/104开发/72终评，两方法对称六候选、独立三种子复验，合计24 GPU小时/最多4卡。旧RL未超过Init/SFT的结论保留。本轮不再重复工具准入。

- 独立checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，branch research/visual-agent-rl-v1-20261024，host pengxingchen-91，共享NAS；起始提交a324b4b9afaedeaa457b6710bf01baa625db559a（准确源码以Git及run snapshot为准）。旧任务已完成、无GPU运行；原reward两项dirty和controls保留。
- 新版本训练/独立重载/CPU controller/现场终评/报告/审计实现，10项相关单测及351项完整测试通过（36.255秒）；协议已冻结e1c9be8fd7f332334d52d6b804eeb6315df9d35f40516e16a8eaef9c927347eb，双臂真实2步smoke及独立重载通过，正式初筛运行中；复验/终评尚未完成。协议与资源索引位于artifacts/answer_bandit_v2，启动后launch.json为唯一run入口。
- 运行：UTC 2026-11-07T07:42:40Z，tmux `answer-bandit-v2-20261107T074240Z`，controller PID2690354；run `artifacts/runs/20261107T074240Z_pengxingchen-91_answer_bandit_v2`。推理源码041a5bf669818a5b6d8759c5637d58abdeaeba61；双臂smoke PID2690424/2690425分别使用GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2和GPU-d1dfbcd1-99f5-e9ba-f62f-b2b50e596c95。实时阶段/PID/累计GPU秒见run/controller.json；launch.json和tmux.json绑定身份。SSH断开不影响tmux内任务。
- 真实smoke：RL 2步/64动作/5个奖励方差题组，LoRA L1变化8.23104441；SFT 2步/L1变化8.58061131，参考权重均未变；两个独立重载概率最大误差均0。smoke_verification.json绑定真实记录，smoke不参与正式训练。控制器已进入screen，当前进程身份以controller.json为准（smoke/reload四worker均完成并退出）。
- 下一：已通过完整测试、冻结、真实smoke/重载→六组双臂初筛→冻结配置三种子→一次性终评→自动CPU验收和推送；不自动追加候选。无卡或预算不足保留部分记录。第二阶段身份绑定继续保留，不启动。

## 2026-11-06 完整在线审计通过，达到RL开发入口

- [完整报告](answer_bandit_online_v1_report.md)：104题/52图现场运行，Init D/R/RO为84/34、87/37、84/34；RL为83/32、87/36、84/33；SFT为85/34、87/36、84/33（正确题/完整对）。RL工具相对自身D+4题/+4对、相对RO+3/+3，开发入口通过；RL未胜过Init/SFT，旧pilot_gain_gate=false保留。区间包含零、来源历史暴露、三类受限回答，不能声称稳定/独立泛化收益。
- 实际104特征+936回答，77物理工具请求/197组件，55可用/22不可用，零缓存；每R/RO策略计77部署请求。全部104决定/936答案复现，特征/logprob误差0；独立审计236输入/2338事件通过21.452秒，完整341测试通过21.676秒。结合上轮真实128动作、8非零更新和保存重载审核，进入RL开发阶段的目标已达到，不把RL执行等同质量胜出。
- 同pengxingchen-91/CIFS任务checkout/分支research/visual-agent-rl-v1-20261024；推理源码5204d91，协议8144249f563ba66fc11da5763a842315ffd2e238c7c7a2e1990a114caf3abf69；唯一run artifacts/runs/20261105T211056Z_pengxingchen-91_answer_bandit_online_v1。controller2664438、online2664446、report2665020均exit0，UTC21:34:19终态，audit2665030亦退出；同host确认无本任务计算/等待器，四卡空闲。
- online1401.669秒，report1.678秒；raw SHA 2eea208aa264c5ed3a00d0fe234a7574b8b552f33db186fc91e02d35daa64617。紧凑原始工具/事件/概率/审计与资源索引Git；模型/独特RL和SFT adapter/完整图像hidden留NAS，路径与SHA见resource_index/protocol。原reward两项dirty与controls未改未提交；交付远端SHA另行核验。
- 本阶段收口，无未完成运行或缺失资源；最后36源图未开放。后续按计划有预算地优化RL质量并保留Init/追加SFT/成本对照，不再重复入口诊断；独立泛化仍需新来源协议。当前不能将RL模型替换Init称作已证明改善。

### 以下为历史记录，不代表仍在运行或当前目标未完成

## 2026-11-06 真实回答LoRA RL/SFT试点完成，有工具收益但无RL额外优势

- [完整报告](answer_bandit_v1_report.md)。正式RL8步/32题/128真实三类动作，7题组有正确性奖励方差、8非零梯度步，LoRA L1变化104.14371417；SFT10步/40题次，L1变化118.98634362。smoke2步也通过，三个checkpoint独立重载概率误差0、参考冻结。已实际执行探索性RL，不是模拟训练或仅拟合路由头。
- 本轮梯度隔离、历史暴露的104题：Init D84/34对、R87/37、RO84/34；RL D83/32、R87/36、RO84/33；SFT D85/34、R87/36、RO84/33。R/RO各77回放调用。RL R比自身D多4题/4对、比RO多3题/3对，但未超过Init/SFT，pilot_gain_gate=false，不能称RL学习胜出。实际在线未运行，最后36源图仍保留，总目标未完成。
- 独立审计通过1160显式前向/498种输入、真实动作奖励/优势/损失、模型预算、FP32 LoRA变化/保存/重载、分折与完整评分。SVD误差1.89e-15、概率9.60e-7、损失7.29e-8；339完整测试通过21.346秒，审计27.677秒。RL模型工作流72.817秒，SFT80.961秒，完整步超8.143秒，明确不是等FLOPs/严格等秒。
- 同pengxingchen-91/CIFS任务checkout/任务分支；推理源码a6b0e29，协议3af3fcd89c387a550c3f2138a8b83ff2bc1831c1292e4a82566180c4911b66bb。唯一run `artifacts/runs/20261105T204422Z_pengxingchen-91_answer_bandit_v1`，controller2661551及10子进程exit0，于UTC20:59:20终态并已确认全部退出，无计算/等待器，四卡空闲；详细进程/成本见resource_index。
- 必需新checkpoint在上述run的train_RL/adapter和train_SFT/adapter，safetensors SHA分别9a6ee0933399b657e0d4389fcd4a7ff1638c72cebf40aca170fc539e6f5807a0、fc754eac549c6ae50b8efed295757e739657023fda27633c72570a243d88da87。NAS现存、紧凑概率/更新/重载/评价和索引Git；缺失须报告，不能重训冒充续接。原reward两项dirty与controls保留，远端交付SHA另核验。
- 下一：冻结当前模型/路由，在完整104题现场提取原Control路由特征、决定调用后实际运行旧V3后端，复现自身D/R/同路由RO及Init/SFT控制。共享同题观察须计实际执行及每策略部署成本；不选已知正例、不训练/换模型、不冒充独立新集。前瞻验收在线Agent开发收益与已有真实RL工程链路，完整保留本轮RL额外收益失败结论；未验证前目标仍active。

### 以下为历史记录，不代表仍在运行

## 2026-11-06 人物候选修正完成，定位改变但答案收益为零

- [完整报告](owner_repair_probe_v1_report.md)。全512fit N417题/171对，与旧T逐题答案相同；D411/166、匹配O408/160。34题人物选择受影响，21次真实CPU定位/57组件、84新回答及956不变分支复用；5执行不可用→可用、2反向变化，仍无新增纠错。repair_gate=false、selected=null，目标未达到。
- 独立审计核验全部公开影响筛选、真实候选、pose、V3像素/74输入/84生成/完整源图评分；4工具哨兵及16哨兵答案与旧记录一致。336项完整测试通过24.210秒，审计9.237秒。无新LoRA训练、RL、保留/在线Agent评价；最后36源图未开放。
- 同pengxingchen-91/CIFS任务checkout/分支research/visual-agent-rl-v1-20261024；推理源码1337b5e，协议6272f2ca70256c847b63b58025e531c59f4f08d1f591cdea11d5f9b1e282d650。唯一run `artifacts/runs/20261105T202712Z_pengxingchen-91_owner_repair_probe_v1`，controller2660353、locate2660357、answer2660752、report2660933均exit0，于UTC20:34:01完成并已确认退出；无计算/GPU等待器，四卡空闲。
- 定位305.306秒、回答101.783秒、报告1.395秒；定位raw SHA a9dac1f3909b52ce23282b9d1bfe45c7e485a36eea966151cc499bdc515b634e，回答raw SHA536a49378d031da54febee183b43912c2a4cd78709ef01382358e176fe29b425，回答权重未变。compact_manifest/resource_index绑定Git紧凑记录和NAS资源；原reward两项dirty和controls保留。最终远端SHA在交付消息核验。
- 下一：基于已有旧V3训练纠错机会与强路由，前瞻冻结一次有预算的工具条件回答探索性RL/同起点追加SFT对照，检验下游学习。按用户允许放宽范围，新工具整体胜出不阻塞独立学习实验；旧失败不追改，探索性RL运行不代表准入/目标完成。须源图内划分、真实采样概率/奖励/KL、非零更新/重载、匹配预算与实际动态相对自身D/控制收益；保留36图不提前打开，停止仅改渲染/线性头。

### 以下为历史记录，不代表仍在运行

## 2026-11-06 纯框观察完成，无匹配单题增益，目标未达到

- [完整报告](box_observation_probe_v1_report.md)。272次新真实回答完成。正式128题/64图：D105题/44对，旧V3 111/49，纯框B107/46，匹配O107/45；B对O纠错2/致错2，仅1个独有视觉纠错（left），未通过前瞻机会门槛，selected=null。无新训练/在线/保留评价/RL，最后36源图未开放。
- 94题原可用、34题原不可用，纯框解释器没有恢复额外可用观察，因此不是覆盖率改善。独立CPU重建238种输入、272生成、真实自动执行/图像/token/文本/评分全部通过；审计13.299秒，333项完整测试通过25.443秒。LoRA冻结，非独立证据属性保留。
- 同pengxingchen-91/CIFS任务checkout/分支research/visual-agent-rl-v1-20261024；推理源码bb0de49，协议a492431cde2738cd2db95a01c2b920ad969a822990754eefe3e2f6b9a56d43f5。唯一run `artifacts/runs/20261105T201510Z_pengxingchen-91_box_observation_probe_v1`，controller2658988、smoke2659000、collect2659318、report2659713均exit0，于UTC20:19:26完成且进程已退出；审计已完成，无计算/等待器，四卡空闲。
- 正式raw SHA 7f608e3a6405e8d9f80e711d42af9449352723d165515c20d7860d74535bb75d；smoke50.101秒、collect204.597秒、report1.707秒。compact_manifest/resource_index绑定Git紧凑原始证据和NAS资源；原reward两项dirty和controls保持不变。交付远端SHA另在消息核验。
- 下一：只读诊断发现64正式源图中4个selected_owner标签为shirt，包含2个旧可用。优先检验人物候选类型选择，冻结公开标签/问题规则后实际定位与匹配回答对照；不从gold或已知失败选样，不把检测标签当人工真值。先证明工具新增纠错机会和源图内可学收益，再开展保留与实际episode/采样更新。停止仅改渲染/置信度头的搜索，目标仍active。

### 以下为历史记录，不代表仍在运行

## 2026-11-06 工具后校验完成，未超过强起点，RL目标未达到

- [完整报告](posttool_verifier_v1_report.md)：1040次真实置信度前向完成，新答案生成0；复用1560个原真实候选。四候选源图CV最好418题/172对，与Init持平；D411/166、固定T417/171、置信度启发式413/166。selected=null，未训练最终头，未开展保留/校准/在线/RL，不把训练缓存组合当动态收益。
- 独立审计通过888种输入的token/像素/模型/原记录核验，1040前向无argmax差异；置信度误差2.67e-15、独立SVD OOF误差6.33e-14。330项完整测试通过22.662秒，审计67.801秒。正式采集469.981秒、fit进程2.245秒。
- 同pengxingchen-91/CIFS任务checkout、分支research/visual-agent-rl-v1-20261024；推理源码a4b1405，协议de371b9e84d9fdc83942c22e35ba38dce26d10cdafd80305a6bf05f3062626ec。唯一run `artifacts/runs/20261105T195214Z_pengxingchen-91_posttool_verifier_v1`；controller2657588及smoke2657600/collect2657775/fit2658143均exit0，于UTC20:00:48结束，审计2658217也已退出，无计算/等待器；四卡空闲。原reward两项dirty和controls保持不动。
- 正式raw SHA a5bead7f89f3f797f2c0841d415076afa8f931c01f4edd65e4ec8541ab924b50；冻结LoRA未变。compact_manifest/resource_index绑定Git紧凑证据和NAS完整运行/教师记录/模型，最终远端SHA另在交付消息核验。
- 下一：工具候选仅36/512与直答不同，优先做训练来源、有预算的观察/回答方式对照，提高真实纠错机会；保持D/同模型/匹配无标记控制，先源图内验证收益，再开放最后36图及实际episode/采样更新。不可继续追调本轮门槛，当前不是缺GPU，目标仍未完成。

### 以下为历史记录，不代表仍在运行

## 2026-11-06 03:27 完整隐藏表示CV无新增优势，未启动新GPU阶段

- [完整报告](hidden_router_v1_report.md)。本轮复用512个已核验hidden和真实D/T，完整2560/原投影32×四岭惩罚×两阈值共16候选，预处理和强7维起点仅训练折拟合。强起点OOF418题/172对/369调用；完整最好417/171，投影唯一同分候选380调用。selected=null、cv_added_information=false，不把未选模型当收益。
- Router/Matched/Shuffle回退到原起点、残差参数0；GPU采样/重载/保留72题/校准106题/在线16题全部未运行，evaluation_status=not_run_no_cv_advantage。最后36图没有新评价答案，目标未达到，也不是资源阻塞。本轮新模型生成/特征前向均0，无新RL。
- 独立增广最小二乘/SVD核验全部折/16候选与向量/源图隔离通过：OOF差5.60e-15、起点3.33e-16、投影1.05e-15。完整表示有效自由度从约104降至0.884，各容量都未胜出；这不证明所有非线性表示无用。325项完整unittest通过22.844秒；fit2.972秒，审计3.969秒。残差RL接口仅合成测试，未冒充实际新采样。
- 同pengxingchen-91/CIFS任务checkout/分支research/visual-agent-rl-v1-20261024。源码89e741e，协议3e7d662bf3922ee286d0ac746d04fdfb6c0c61e3207880274e5a9a9448aba514。终态run `artifacts/runs/20261105T192747Z_pengxingchen-91_hidden_router_v1`，controller2656412于UTC19:27:47完成且stages=[]；fit2656382及controller均已退出，无计算/GPU等待器。本轮GPU使用0。可选threadpoolctl探测缺失，在冻结前改用显式BLAS线程环境变量，无安装或正式失败重试。
- 新协议/清单/OOF/小头/审计Git，原hidden绑定旧collect NAS路径/SHA，resource_index和compact_manifest已写；原reward两项dirty和controls未改未提交。交付远端SHA另在消息核验。旧数据/模型/运行均保留。
- 下一已授权方向：停止调用前同类参数搜索，检验工具返回后的同题答案校验。固定前调用策略，只用实际观察和同题D/T预测置信度，禁止gold/跨题配对答案进入策略；fit源图内冻结低复杂度校验器，与固定选D/T及匹配无标记观察控制比较。先收集fit工具后公开特征并核对输入/权重，真正动态评价必须同episode生成候选再选择，计入双候选与工具成本。CV通过后再开放最后36图；不把缓存拼接或额外计算隐去来宣称收益。目标仍active。

### 以下为本轮历史记录，不代表仍在运行


## 2026-11-06 03:05 配对目标训练仍回退起点，实际联合奖励更新已核验

- [完整报告](paired_policy_v1_report.md)。本轮实质进展，目标仍未完成。Utility/Supervised同8参数起点、400非零梯度步，完整保存四个检查点；五折冻结选择均选0，最终三策略同函数、选中参数delta0。Utility400 OOF净+7题/+4对/232调用，起点+7/+6/369；Supervised400为+2/+1/168。未追改配对优先排序。
- 因选型失败，保留72题/校准106题/在线16题明确未运行，evaluation_status=not_run_identical_selected_policies；最后36源图无新答案。不能将工程检查当效果通过。
- 配对奖励仅离线合并，模型/路由仍逐题独立输入。16fit源图×2联合轨迹共64实际回答，28选T/22缓存可用、56正确。16源图两轨迹的正确性奖励差全0，本次非零梯度只来自成本，不能称学到配对纠错。SGD梯度norm0.003183807112、参数L1变化0.000299961106，另进程重载64预测一致，smoke头不用于评价，回答LoRA不变。
- 事后训练池诊断发现期望/阈值执行差异：按概率采样时，起点→Utility400期望题414.304→415.912、配对168.750→169.093、调用272.271→239.168；但原强阈值起点为418题/172对。因此不能换弱采样控制来宣称成功。audit.fit_audit保存公式结果，未用于改变本轮选型。D/T oracle432题/184对是gold上限，不是策略成绩。
- 同pengxingchen-91/CIFS任务checkout/分支research/visual-agent-rl-v1-20261024。源码e5061f9，协议1a2518964690442eac7ef3f42aa93364bf450981e033e4f6ab66370d9287b07c，唯一run `artifacts/runs/20261105T190407Z_pengxingchen-91_paired_policy_v1`。controller2654656、smoke2654729、reload2655109均exit0并退出，UTC19:05:29结束，无计算/等待器，四卡空闲。
- 321项完整unittest通过22.689秒；最终独立审计5.971秒通过64生成/32特征/48输入，独立NumPy Adam/全检查点最大误差3.43e-15，Torch配对梯度误差3.25e-19、更新误差0。raw SHA4c9090c7dfecb36e1853c08f5b23c6906554d998b3506e4412874e493103890a。紧凑证据/小头Git，完整run/hidden/视图/冻结Control权重NAS，资源索引已写。原reward两项dirty与controls未改未提交；最终交付远端SHA另在消息核验。
- 下一已授权方向：不再只换7维头损失，复用已保存的完整公开隐藏向量，做低复杂度工具收益预测对照；降维/标准化/拟合仅训练折，冻结一致的训练目标/选择指标/执行方式，保留强阈值起点和匹配控制。先源图CV证明新增信息再开放最后36源图。当前采样期望改善只是线索，不是RL准入；真实动态相对D/匹配控制收益仍待证明，目标active。

### 以下为本轮历史记录，不代表仍在运行


## 2026-11-06 02:49 直接收益训练选择失败，真实采样/更新/重载工程检查通过

- 本轮为实质进展，目标仍未完成。[完整报告](utility_policy_v1_report.md)。同起点Utility/Supervised各400非零梯度步，但源图五折均按冻结规则选第0步；选中头与Init逐参数相同，参数delta0。Utility从0到400步：OOF净题目仍+7、调用369降235、净配对+6降+4；Supervised400步为+3/+2/226调用。未改选择排序，不把日志更新当策略改善。
- 因三组最终策略是相同函数，不可能满足严格控制优势，保留72题/校准106题/实际在线16题明确未运行，evaluation_status=not_run_identical_selected_policies。最后36源图未暴露新答案，不能标为已验证。当前development_gain_gate=false。
- 完成预定32fit题×2次真实Bernoulli动作采样及64次实际VLM回答，31选T/20缓存视图可用，正确55；缓存视图不冒充实际后端。1个采样对正确性不同，奖励梯度不只来自成本。一次真实REINFORCE SGD0.05更新，梯度norm0.04893538，参数L1变化0.00614095，另进程重载64预测完全一致；smoke头未进入评价，回答LoRA保持原Control。
- 同pengxingchen-91/CIFS任务checkout/分支research/visual-agent-rl-v1-20261024。协议7499c9ea33d25db37777d580a479d93f72ced59a80d7ddae68c7747a15cf62c0，真实run `artifacts/runs/20261105T184808Z_pengxingchen-91_utility_policy_v1`，推理源码11ddc9e。controller2652995、smoke2653129、reload2653360已exit0且退出，UTC18:49:31结束，四卡空闲，无任务计算/等待器。
- 317项完整unittest通过21.761秒；独立CPU审计5.582秒通过64生成/32特征/47种输入，NumPy复算全部Torch优化/选择最大1.22e-15，Torch反核真实NumPy采样梯度误差6.94e-18，更新误差1.08e-19。audit.json与completed保存证据。engineering_sampling_update_reload_passed=true不代表收益/目标通过。
- 初次Git提交受本会话status短暂锁影响，未删锁，fit在JSON源码hash冻结后执行，成功提交89d45ae；首个控制器语法错误在任何run/模型加载前退出，修复提交11ddc9e后唯一实际运行。preflight_failures.json保留。紧凑证据随Git、完整hidden/视图/原冻结权重/环境NAS；原reward两项dirty和controls未改未提交。最终交付SHA在交付消息核验。
- 下一已授权推进：将训练目标对齐配对主指标，仅训练奖励聚合同源两题，动作输入仍逐题独立；同起点监督控制、fit源图内选择，先验证配对奖励/梯度，再冻结新保留36图一次性评价。不得根据本轮已知CV追改v1选择；工程链路已证明，后续聚焦真实动态收益。仍须相对D和匹配控制的收益才能声称RL准入，目标保持active。

### 以下为本轮历史记录，不代表仍在运行


## 2026-11-06 02:32 保守路由完成：两集合略有净增，但未超过随机路由

- [完整报告](conservative_router_v1_report.md)。目标未达到，本轮实质实验已完成。fit512源图五折27候选选7维/岭0.2/阈值0，OOF净+7题/+6对；全fit一次精确岭拟合，匹配pair-shuffle控制，保存重载一致；无新VLM训练或RL。
- 新保留176题/88源图：D141/56、T142/56、O139/54、Router142/56（120调用/79可用）、Shuffle142/56、Router_O139/54；Router纠错5/致错4，净+1。校准106题：D78/29、T81/31、Router80/31（64调用/33可用）、Shuffle80/31、Router_O80/31；纠错4/致错2，净+2。全部格式错误0；两集合均未超过Shuffle，预登记门槛false，不用小幅D增益宣称策略学习获益。
- 预定保留前16题真实在线：D13/5、Router12/4；10自主调用/8可用/2不可用、28组件调用，缓存命中0。所有动作/状态/答案与离线相同，特征差0，执行复现通过但收益下降1题。在线属于保留子集，不另算独立证据。
- 同pengxingchen-91/CIFS任务checkout/分支research/visual-agent-rl-v1-20261024。唯一run `artifacts/runs/20261105T180657Z_pengxingchen-91_conservative_router_v1`。evaluate源码38adeb7，live81d0628，核心SHA一致，协议615b969bd21cc8eef1773fd55da3a270323f0f115b4b740fb01eb7f6afebc345。controller2650134、evaluate2650207、live2651042均exit0并已退出，UTC18:32:13结束；无本任务计算/GPU等待器，四卡空闲，未干预他人任务。
- 313项完整unittest通过21.662秒；独立CPU审计49.337秒通过1724回答/298特征/758种token输入、像素/后端、独立SVD全部CV与头，最大CV误差3.16e-15；两头误差5.55e-17/3.75e-17。audit.json、transitions和runtime_reproduction保存证据。evaluate原始SHA94f30ae0999e322ac65b07a173706eea69dc497d004915276473db9c8d8427f7；全部模型权重未变。
- 准备原拟每层30图但剩余26/36/22/40而失败，在拟合/推理前冻结每层22图，保留其余36源图；一次提前fit因协议未生成失败，无产物。协议/报告保留事实。紧凑记录/头/分折/审计随Git，完整run/hidden/权重/图像在NAS，resource_index和compact_manifest绑定。原reward两项dirty与controls未改未提交；最后交付SHA在交付消息核验。
- 下一动作：针对稀疏非零收益，前瞻冻结train-only动作收益优化与同起点监督控制，先做实际采样概率/奖励/非零更新/保存重载检查；不再扩展同类岭回归网格。模型选择只限fit源图交叉验证，剩余36源图仅在新协议冻结后一次性检验，已暴露集合固定报告。属于探索性方法修正，不把本轮判为RL准入；动态相对D/匹配控制净收益仍须证明，目标仍未完成。没有本轮以外后台任务。

### 以下为本轮历史执行快照，不代表仍在运行


## 2026-11-06 保守路由已冻结，真实保留来源评价运行中

- 同pengxingchen-91/CIFS任务checkout/分支，前轮已停止，未修改原reward两项dirty及controls。冻结源码38adeb7，协议SHA615b969bd21cc8eef1773fd55da3a270323f0f115b4b740fb01eb7f6afebc345，源码已推送。
- 原每层30源图准备失败：剩余层数26/36/22/40；在任何拟合/推理和协议写入前改为每层22，共176题88图，其余36图保留。一次提前fit因协议不存在退出，无训练。机器协议/中文协议保留原因，不按结果选来源。
- fit512题源图五折27候选已按冻结规则选7维/岭0.2/阈值0：折外净+7题/+6对，折净[4,0,1,3,-1]。完整fit仅重拟合一次并匹配pair-shuffle控制，保存重载一致；不等于样本外收益或RL完成。
- 唯一run `artifacts/runs/20261105T180657Z_pengxingchen-91_conservative_router_v1`，controller2650134；正在evaluate保留176+校准106的1692次真实生成，之后预定保留前16题实际在线。只用GPU0，不能重复启动。训练/推理不读取gold；旧fit特征按原raw SHA复用。
- 下一：等待本run终态，独立SVD复算全部CV/选择/头、CPU输入/像素/评分/后端审计，全量测试与报告。尚无本轮保留集结论，无RL更新；目标仍未完成。


## 2026-11-06 01:41 独立路由完成：校准/在线改善，但隔离验证退化

- 本轮为真实进展，目标仍未达到，不是资源阻塞。[完整报告](decoupled_router_v1_report.md)。回答Control LoRA完全冻结，训练Router/Shuffle各40参数头、400次非零梯度更新，保存重载一致；没有新VLM/LoRA训练或RL。
- calibration106题/53对：D78/29、固定T81/31、固定O81/31、Router83/32（64调用，37可用）、Shuffle79/30（63调用）、Router_O83/33。Router相对D纠错5/致错0，5次均可用；对D配对差+5.66pp，95%区间[0,+13.21]。校准有净改善，但Router未严格超过同选择无标记图，预登记开发门槛仍false，不追改原失败。
- 隔离validation256题/128对：D207/80、T201/80、O203/80、Router200/79（156调用）、Shuffle208/82、Router_O201/78；Router纠错5/致错12，净−7。fit512题：D411/166、T417/171、Router423/176、Shuffle412/168、Router_O411/164，收益标签21正/15负/476零。fit/validation路由是离线反事实组合，校准六条件全真实生成；不能只挑校准正分宣称稳定泛化。
- 预定calibration前16题/8源图的真实在线：D14题/6对，Router15题/7对，6次自主后端/5次可用/1次不可用，纠错1/致错0；全部选择/可用状态/答案与缓存评价一致，公开特征最大差0。在线是校准子集的执行复现，不增加独立样本数；evidence_verified=false。
- 唯一run `artifacts/runs/20261105T165950Z_pengxingchen-91_decoupled_router_v1`，同pengxingchen-91/原CIFS任务checkout/分支research/visual-agent-rl-v1-20261024。源码78dd16c，协议SHA262cbcb4cae9650101262ceb2392728f0d139eb72bba798204af2785e383b968。5阶段exit0，UTC2026-11-05 17:41:19完成。controller2646141及2646216/2646454/2647589/2647730/2648043均已退出，CPU审计exit0，无计算/GPU等待器，四卡实查空闲，未干预他人进程。
- 309项完整unittest通过22.238秒；独立审计105.678秒通过2996次生成/898特征/2391种token输入、像素与公开特征、独立NumPy Adam、路由/评分/区间和真实后端SHA。两组优化器独立复算最大误差5.55e-17/3.79e-15。成本分列特征前向及回答，离线缓存不当作在线加速。证据入口 `artifacts/decoupled_router_v1/audit.json`。
- 原始隐藏向量/图片/权重/完整source_snapshot留NAS，紧凑raw/head/projection/核验/报告随Git；跨非NAS需转移原隐藏向量和冻结Control权重，不悄悄重算当作精确恢复。resource_index.json记录身份及存储。原reward两项dirty和controls保留；初次Git连接停滞已只停止本任务push/ssh后限时重推成功，最终交付SHA另在交付消息核验。
- 下一唯一已授权方向：fit池内按源图做路由交叉验证，降低特征/模型容量并比较保守收益估计与不调用基线；固定选择规则后用尚未参与本轮路由的保留train来源验证，再完整开发评价。旧validation已暴露、校准不可用于个例规则或阈值选择；不重跑本轮，不忽略其负结果。真实采样概率/奖励、非零RL更新和保存重载仍待满足，不能把当前测试或局部正分当成目标完成。

### 以下为本轮历史执行快照，不代表仍在运行

## 2026-11-06 01:00 独立路由真实实验运行中

- 源码freeze78dd16c，唯一run `artifacts/runs/20261105T165950Z_pengxingchen-91_decoupled_router_v1`，controller2646141；smoke2646216已exit0/53.061秒，实际8题特征与24条回答完成。collect2646454已完成768题×D/T/O共2304条及公开特征（raw SHA71d0ee872d53913d7e24d0dbe7ea77a7fff9c0784c7947723c0a28d464bfd160）；fit2647589 exit0/5.738秒，两组400次非零梯度更新/精确保存重载。fit收益21正/15负/476零，Router/Shuffle在fit分别调用293/279次。evaluate2647730已启动106题×六条件；不要重复启动。
- 308项完整unittest通过22.357秒，真实CPU/GPU资源正常；新独立审计器包括NumPy重算Adam，不把实现当已核验。尚未fit或校准，不按中途结果改参数。
- 初次推送连接停滞，独立限时ls-remote确认远端仍8c14120；已核验PID/命令身份后仅停止本任务push shell2646139/git2646143/ssh2646144，启动有限时重试；compute2646141/2646454不受影响。限时重试已成功推送78dd16c；最终交付SHA仍待收尾核实。

## 2026-11-06 独立路由阶段已冻结，待执行

- 上轮属于真实进展，目标仍active；本轮接续“固定回答、单独路由”。同pengxingchen-91/原CIFS/任务checkout/分支，基点8c14120，前轮进程已退出；初查两张空卡，原reward两项dirty与controls保留。
- decoupled_router_v1冻结上一轮Control回答权重（其校准表现有历史暴露），新增39维公开前答案特征和Router/Shuffle匹配收益头；512题fit、256题report-only validation、8题smoke，与上一轮追加SFT源图隔离，106题固定校准/前16题实际在线。协议SHA262cbcb4cae9650101262ceb2392728f0d139eb72bba798204af2785e383b968，详见[协议](decoupled_router_v1_protocol.md)。
- 3项针对测试通过；不更新回答LoRA、不重跑已完成旧阶段、不按校准挑阈值。新架构门槛前瞻冻结，旧失败不追改；RL入口仍需真实收益和后续采样/更新/重载证据。
- 下一：唯一controller顺序smoke→真实D/T/O+特征→fit-only头训练→六条件校准→按需真实在线→独立核验。尚无本轮效果或RL完成结论。

## 2026-11-06 00:35 匹配动作学习完成：真实调用已发生，动态收益门槛未通过

- 持续目标仍未达到；本轮是实质进展，不是资源阻塞。[完整报告](single_turn_agent_v1_report.md)。两组各530槽/67次有效更新、同V640初始化，smoke和独立保存重载成功；未运行新RL，不追改本轮收益门槛。
- 校准106题/53对：V640直答76/27、固定74/24、动态76/28（0调用）；Control78/29、81/31、78/29（0调用）；Agent78/29、81/30、77/29（1调用）。全部格式失败/unknown为0。Agent动态没有超过自身直答或匹配Control，配对向量完全相同；不能宣称收益或独立泛化。
- Agent固定工具纠错5、致错2，净+3题；校准唯一调用工具不可用，D/T/动态都错。少掉1题发生在未调用时，自由生成与强制answer前缀给出不同答案，原始JSON拼写一致，具体数值/生成机制未隔离。下一方案应分开动作与答案，不能把该差异归因于工具致错。
- 实际在线16题（3正例+13预定随机train）：固定13/16，动态11/16，2次自主调用/2次后端status=ok，均为同一攀岩源图body/screen且答案正确；不是两个独立源图。总18次真实后端/43组件调用，缓存命中0。已知正例事后助手复核有疑似错框/指称模糊，非盲/非独立；没有改标签或输入，evidence_verified=false。
- 唯一run `artifacts/runs/20261105T154021Z_pengxingchen-91_single_turn_agent_v1`，主机pengxingchen-91、原CIFS任务checkout和分支research/visual-agent-rl-v1-20261024。推理/训练源码a0f01ce，协议SHA d23a3a7c9683efe0cec553c5504edfbfdfd508a5915551dc504a2a8e345153ad。8阶段全部exit0，2026-11-05 16:34:47 UTC完成。controller2641019及2641031/2641447/2641686/2642744/2643156/2643440/2643719/2643993均已退出，审计exit0，无本任务计算/GPU等待器；四卡实际空闲，未干预他人进程。
- Control训练995.159秒、Agent1021.957秒（循环/保存收尾墙钟）；最终adapter SHA分别8abe142a9558f09a8b4059319c8b212ca3eabc1ebc48092333f98248b5afaa19、bdd7f1d23f601327ec87c292c925a2da3e8479b8a6ed38c2850f70f762c212fa，完整权重仍run/train_Control/adapter和train_Agent/adapter，非Git资源。不静默重训；resource_index.json记录存储/传输要求。
- 最终305项unittest通过20.950秒，独立审计41.855秒：997生成回合/483种输入、工具像素与18份实际后端raw、两组匹配槽、515种训练掩码及逐批token、权重/计分/区间核验passed；initial_checkpoint_audit另从原V640 safetensors逐张量复算两组变化。紧凑训练/推理/实际后端记录、核验和报告随Git，完整run/图像/权重/环境NAS。原reward两项dirty及controls保留；交付提交区别于训练源码，最终远端SHA在交付消息核验。
- 下一唯一已授权方向：版本化分离调用决策与答案生成，固定回答模型/条件，单独学习answer/locate二选一路由。先在train池冻结真实D/T收益、动作概率与采样检查，保留同起点控制和既定开发评价，不能按本轮校准个例设规则；真实动态收益、采样奖励和非零更新/重载证据仍须满足后才能宣称RL入口完成。不要重跑本轮训练/评价，不回到无边界视觉工具搜索。

### 以下为本轮历史执行快照，不代表仍在运行

## 2026-11-05 23:40 单回合匹配训练运行中

- 冻结源码a0f01ce已推送，协议d23a3a7c9683efe0cec553c5504edfbfdfd508a5915551dc504a2a8e345153ad。唯一run `artifacts/runs/20261105T154021Z_pengxingchen-91_single_turn_agent_v1`，controller2641019，launch.json定位；不要重复启动。
- smoke2641031 exit0/50.274秒，1次真实非零更新、参数L1变化45.3852；新进程reload2641447 exit0/34.110秒，实际载入hash ef259556d50d7bf8d4a96647fbe5fb629e8d04907cedf4849408a45c83076791 与保存一致，8次生成完成。正式Control2641686已exit0/1021.356秒（训练995.159秒），67/67有效更新、保存hash6411a46c26f9deb447f7966da1b76dc3d05c7c3cafd6c560e61a5e75817f7fee；Agent2642744已exit0/1056.520秒（训练1021.957秒），67/67有效更新，保存hash6ef8a8cea18731ddd59af4e2f207f6937dbf6270297e3aceaa4d8b459db3e198；三模型校准阶段已启动，首个V6402643156。
- 305项完整unittest通过41.270秒；后续审计脚本已实现但须等完整run再执行，不把实现当验证。预定三模型106题三模式及Agent16题真实在线均未完成。当前仍无Agent正收益/RL就绪结论。
- 对3个已知teacher正例做事后助手图像检查（非盲/非独立、human_review=null）：1框大致相符但宽，1疑似框错较低脚，1“前方脚”指称模糊；positive_visual_review.json保留，不改标签/几何或训练清单。严格回答纠错不等于定位正确。

## 2026-11-05 单回合匹配训练已冻结，待真实执行

- 上轮为真实进展；本轮承接同起点Control/Agent训练与动态评价。同主机/原任务checkout/分支，基点a2ad91b，前轮全部任务已停止，4卡空闲，原reward两项dirty和controls保留。
- 新single_turn_agent_v1协议SHA d23a3a7c9683efe0cec553c5504edfbfdfd508a5915551dc504a2a8e345153ad，见[协议](single_turn_agent_v1_protocol.md)：530槽共同打乱、一轮67步、lr5e-5、末步10%；独立V640起点。106题三模型三模式校准及16题实际在线检查均事前冻结。
- 3项针对测试通过；模型/数据依赖沿用已核验资源，不重跑教师。下一执行smoke→真实保存重载→两组训练→校准/在线→独立核验，不按中途效果改变参数；尚无本轮训练/收益结果。

## 2026-11-05 23:29 单回合动作教师完成：3个跨左右视觉正例，匹配训练待执行

- 本次续接交付教师阶段：[中文报告](single_turn_teacher_v1_report.md)。256题/128对，D203题/82对、T209/87、O203/82、自由决策A196/78；全部格式失败/unknown为0，A调用0。不是Agent收益或RL就绪。
- V3可用164题：D136、T139、O133；不可用92题：D67、T/O70。总提升含提示差异，不能全归视觉。严格D错/T对/O错且可用3题（左1/右2），满足预登记“存在真实机会即可开发训练”；未追改旧BOX/CROP门槛。两组各530槽已生成，只有12个加权调用决策目标不同，全部历史/掩码/顺序匹配；没有新SFT/RL。
- 同主机pengxingchen-91、原CIFS任务checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024。推理源码92b50c6a4bd11ee557ca4dd57364c12704dc3fbc；协议SHA d99cbcda93d02cd98157870047d5ab9bd1b9467569cfb3b7811b680888808758。正式run `artifacts/runs/20261105T151516Z_pengxingchen-91_single_turn_teacher_v1_formal`，raw SHA e511974026b6ad62e4fe13edcecac817c7b85ee804a741fd46edfaee68030d17，15:28:55 UTC完成。smoke路径/原controller真实中断见下条历史及resource_index；未重跑已完成smoke。
- 合计1056条逻辑记录/958次真实生成（正式1024/932、smoke32/26）；全部原始输入/生成token、像素重建和独立计分通过，515种训练掩码核验通过、最大670 token。302项完整unittest通过21.114秒，审计44.781秒；审计入口 `artifacts/single_turn_teacher_v1/audit.json`。运行snapshot中核心SHA与冻结协议一致。
- controller2639076、smoke2639087、formal2639533均已退出；CPU核验命令exit0，无本任务计算/GPU等待器，未停止他人进程。GPU4f0efbd8已释放。模型/环境不变；紧凑raw/config/status、匹配数据、报告/核验随Git，完整run/图像/权重NAS，resource_index.json记录存储边界和校验。原reward两项dirty及controls保留。交付提交区别于推理源码；最终远端SHA在交付消息核验。
- 下一唯一已授权阶段：冻结训练参数/固定校准评价，从V640独立执行匹配Control/Agent动作学习，验证真实自主调用及相对自身直答和匹配控制的收益，再做采样奖励/非零更新/保存重载的RL入口检查。教师阶段已完成，不重跑生成、不把3题训练机会当泛化证据。当前持续目标未达到。

### 以下为本轮历史执行快照，不代表仍在运行

## 2026-11-05 23:15 单回合动作教师正式生成进行中

- 代码freeze92b50c6已推送；302项完整unittest通过（22.084秒）。smoke run `artifacts/runs/20261105T151338Z_pengxingchen-91_single_turn_teacher_v1/smoke` 已完成32条，raw SHA a8bce18faf1109faefa7d694d462204719084bd0800f82ed60f015d4ab216de8。
- 原controller2639076在smoke2639087成功退出60.207秒后即时检查无空卡，真实终态failed保留；formal从未启动。稍后一次实查GPU4f0efbd8空闲，新建独立正式run `artifacts/runs/20261105T151516Z_pengxingchen-91_single_turn_teacher_v1_formal`，PID2639533，实际命令/主机与来源见formal_launch.json。不是重跑smoke或恢复部分推理。
- 当前正式目标1024条，尚未完成；不要重复启动。完成后build正式目录、audit_single_turn_teacher.py分别传入正式和smoke目录，进行实际processor/像素与独立评分/匹配槽审计。没有新SFT/RL或动态收益结论。

## 2026-11-05 单回合动作教师已冻结，真实执行待启动

- 续接最新已授权阶段；同主机pengxingchen-91、原CIFS与任务checkout/分支，前轮任务已完成，无其他本任务进程。基点6c2819a，原reward两项dirty和controls保留。
- 新版本single_turn_teacher_v1，256题新诊断来源train、8题smoke、D/T/O/A四条件；V3自身可用性匹配O，允许locate的新决策提示，最终工具回答保持正向单回合接口。协议见[single_turn_teacher_v1_protocol.md](single_turn_teacher_v1_protocol.md)，SHA d99cbcda93d02cd98157870047d5ab9bd1b9467569cfb3b7811b680888808758。
- 已完成输入/历史模型绑定检查及4项针对测试。严格D错/T对/O错调用监督与两组匹配槽、调用题4倍权重在看结果前冻结；放宽至存在真实机会即可开发匹配SFT，不改旧候选门槛、不代表RL就绪。尚无本轮结果/训练。
- 下一动作：一张空卡顺序smoke/formal，完整输入/输出/图像与独立计分核验，生成可复查匹配训练数据；不启动已完成probe。完整run由launch.json定位，不支持resume。随后训练/真实动态收益/RL入口检查仍待执行。

## 2026-11-05 22:37 关系工具v2完成：候选未过门槛，下一阶段验证单回合V3动态选择

- 用户已恢复目标执行，GPU资源障碍解除；本轮v1失败诊断及v2正式实验、独立核验均完成，持续目标仍未达到。[完整中文报告](relational_tool_probe_v2_report.md)。没有新SFT/RL，不能宣称Agent已获益。
- v2 formal160题×6条件960条、smoke8题×6条件48条，实际基础定位80+4次；正式69/80可用，11次输出数组而非对象，按冻结规则不可用。正式回答916次真实生成+44次精确复用，smoke48次生成；含定位总1092条逻辑记录、1048次真实模型生成。v1原0/4可用和48条smoke原样保留；v2四组smoke输入和生成原文与v1逐字相同，只有完整JSON外壳解析兼容改变。
- 新验证128题/64源图：OLD_D96题/37对、D97题/36对、O95题/34对、V3单回合100题/40对、BOX90题/32对、CROP97题/35对。BOX/CROP均未通过预登记门槛；CROP有5个可用纠错，4个独有视觉纠错覆盖左右，但小于8题要求，不改写门槛。V3−D配对+6.25个百分点，95%区间[−1.56,+14.06]跨零，仅为探索线索。
- O可用性匹配的是新定位，不能直接当作旧V3完整匹配控制。另标明为事后探索的共同可用80题：V3正确62题/25对、O60题/22对、D59题/21对；V3−O单题区间跨零，3个独有视觉机会均gold right。历史train池与pilot暴露保留，非独立泛化。
- 预选16图助手复核未看本轮答案/gold几何：11目标看似合理、3过宽/模糊、1错目标、1不可用；human_review=null/evidence_verified=false。不改框、标签或模型输入；端盘子的手被误框成拿披萨的手等真实缺陷已记录。
- 主机pengxingchen-91、原CIFS、checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024。唯一v2 run `artifacts/runs/20261105T141903Z_pengxingchen-91_relational_tool_probe_v2`，源码5485aeb2dc811ab3cbb29f2792a62e8c7ae9e565；smoke79.493秒、正式1023.320秒，2026-11-05 22:37:26北京时间计算完成，均exit0。协议SHA686a55b1d0327dfa155e3240549cdf6b33333e539cad2cbc2254d285e47e8810；正式回答raw SHA cafc02afef0f03ffda522d2451ba2e9695ad11196e8badbe27ed638bc004055d，定位raw SHA cf9bfd1bd9c2f7e0026f2f6adf86c578311a3ce32f5e42aace033f25e41d8ba9。
- v1 controller2635027/smoke2635034及v2 controller2635889/smoke2635897/formal2636144、CPU审计2636784均退出；任务tmux/计算/GPU等待器为0，临时HTTP关闭。GPU UUID72f3be6a-e5c2-ba94-bfd8-48a7658e21f2已释放；未干预他人进程。初始NAS Git检查缓慢但已完成，没有遗留检查命令。
- 298项完整unittest通过（20.534秒），v2 1092条输入/生成token、自动位置解析/像素重建、84整数单元/24区间独立核验passed；事后V3另102组匹配输入/6整数/2区间passed。Chromium160卡片/1120原文/405图像路径解码、零页面错误，截图已查看。证据入口 `artifacts/relational_tool_probe_v2/results/delivery_audit.json`。
- 模型/环境沿用原Qwen3.5-4B、V640（adapter SHA876c07f38e67ca7702f121538a7a4e540d9fdf051b3beb6c3ac46399529634d3），无安装/下载/训练；实际env `/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python`。定位额外VLM时间与回答成本分列cost_accounting，不能把离线源图复用计为在线免费工具。紧凑raw/config/status/报告和复核图随Git并逐字SHA验证，完整run/source_snapshot/权重/原图仍NAS；resource_index定位，旧reward两项dirty及原controls保留。最终交付提交与推理源码区分，远端SHA在交付消息核实。
- 下一唯一已授权方向：冻结单回合V3匹配动作学习与RL入口验证，使用自身可用性匹配O、同起点直答/训练控制，检查真实自主调用、采样概率/奖励、非零更新与保存重载，再决定探索RL。尚未执行；不再次启动本轮已完成probe，不把固定或事后探索成绩当作Agent正收益。

### 以下为本轮及资源等待的历史过程，不是待重启指令

## 2026-11-05 22:14 恢复执行：v1序列化失败已核实，v2兼容修复已冻结

- 用户确认空卡并要求继续目标；同主机/原CIFS/任务checkout和分支，基点d314016，前轮本任务已停止。本次GPU检查空闲，已恢复真实执行；目标尚未达到，不能把旧资源blocked或CPU通过当作当前实验结论。
- v1 run `artifacts/runs/20261105T141244Z_pengxingchen-91_relational_tool_probe_v1`，controller2635027、smoke2635034，源码d314016；smoke实际完成4次基础定位和48条回答，exit0，95.944秒。定位4/4输出带完整json围栏，严格v1解析均不可用，controller按协议禁止formal并终态partial；真实进程已退出，原样保留，不重写v1结果。
- v1 smoke独立重建52组输入/输出token及解析通过，紧凑原始记录在completed/smoke，索引smoke_failure_audit.json；formal未启动，不计为正式负结果。
- 已版本化修复relational_tool_probe_v2，只解包整个输出为单个JSON代码围栏的外壳，仍使用v1全部严格坐标/字段检查，不修补任何坐标或额外文本。提示、模型、样本、六条件和门槛不改，输入JSONL与v1逐字相同，原v1核心保持冻结。协议见[兼容修订](relational_tool_probe_v2_protocol.md)，SHA686a55b1d0327dfa155e3240549cdf6b33333e539cad2cbc2254d285e47e8810。
- 4项新针对测试及298项完整unittest通过（20.534秒，v2/tests_full.log）。v2源码freeze 5485aeb2dc811ab3cbb29f2792a62e8c7ae9e565已推送，run `artifacts/runs/20261105T141903Z_pengxingchen-91_relational_tool_probe_v2` 已在tmux spatialframe-relational-tool-probe-v2启动，controller2635889/smoke2635897；不重复启动。预定48条smoke→960条formal，效果尚未验证。另预选16源图（smoke4/pilot4/validation8）作不看本轮答案的助手几何检查，非独立人工真值。旧reward两项dirty和原controls保留。

## 2026-11-05 关系定位工具probe：资源阻塞（三次确认），尚未开始真实推理

- 持续目标为继续修正并达到可以进入RL，用户允许适当放宽限度；目标未达到，第三次资源核验后标记blocked。前轮属于已完成的有效负结果，本轮不修改它。当前方案和探索门槛见[新协议](relational_tool_probe_v1_protocol.md)。
- 同主机pengxingchen-91、原CIFS与任务checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024；基点816ba617e17e59fb08e4ca903d0fcfc5b9aa080b，fetch后0/0。前轮交付已停止且无任务进程；原reward两项dirty和上轮未跟踪controls原样保留。
- 新版本relational_tool_probe_v1：基础Qwen3.5-4B在关闭V640 adapter后按中文完整指称预测人物/目标框，严格失败返回不可用；随后恢复V640做OLD_D/D/O/V3/BOX/CROP六条件。无下载/安装/训练/人工框替换；工具不输出左右答案。基础工具额外推理成本必须单列。
- 已冻结32题pilot、128题新来源train validation和8题独立smoke；正式960条、smoke48条。协议SHA42ed86d4ede207e0090a67452e8619a240c4d9ea72aa22d53d93cc3cc405cc4c。新工具核心源码已绑定协议，不再修改；测试/审计/交付脚本另列Git身份。10项针对测试与294项完整unittest通过（含真实PEFT关闭/恢复和候选门槛拒绝测试），详见tests_full.log。
- CPU准备阶段曾观察到四卡空闲，但实际启动时四卡均被其他计算占用，preflight在加载模型/创建run前失败；20秒短复核仍无空闲卡。driver列PID3225951但本机ps无法解析，不能据此判断占用已停止。无本任务计算/GPU等待器，无smoke/正式结果，未停止他人进程。具体GPU快照与日志在preflight.json/controller_console.log。
- 源码freeze b39cf666e49877f350589d072f4a5d71743a0d6f已推送并核实远端SHA；294项完整unittest通过（21.170秒），冻结输入/核心源SHA复核通过。当前交付是准备就绪和真实资源缺口，不是实验成功或RL就绪。目标active，首次资源阻碍不标blocked。
- 下一步：检查同主机/checkout无其他写者及一张实际空闲GPU，保留当前controller_console.log作为preflight证据，使用新日志启动scripts/run_relational_tool_probe.py于tmux。该controller创建新UTC+host run，smoke8题/48条至少一个可用自动定位后正式160题/960条；无需重新prepare，不改冻结核心、不重做旧实验。随后执行audit_relational_tool_probe.py --run RUN并完成视觉/页面审查和结果交付。后续匹配动作学习及RL进入检查仍待真实工具机会，不能跳过或把本轮CPU测试当作替代。

- 第二次目标续接：同主机/原mount/分支、基点fad55ea，未发现其他本任务写者或launch/run。四GPU持续被driver PID3225951占用；本轮没有重复启动controller、没有GPU等待器，资源缺口第二次出现，目标仍active。
- 已新增并执行check_relational_probe_inputs.py（不改冻结核心/协议）：CPU实际processor编码168题/84原图/84定位描述，共588组OLD_D/D/V3/grounding输入，最长662 token，加输出256低于8192。cpu_input_preflight.json保存每组token SHA和图像grid；无模型权重加载、无生成、新BOX/CROP图像尚不可验证。此证据排除已知输入侧上下文问题，不能替代真实效果实验。
- 新工具后294项完整unittest通过（20.484秒，tests_cpu_preflight_full.log）。冻结协议SHA不变，任务计算已退出；资源快照与第二次阻碍记录在resource_check_2.json。下一动作仍为一张空闲GPU上的原冻结smoke→formal；不重新prepare、不改旧原始记录，真实候选/Agent/RL收益均待验证。

- 第三次目标续接：基点9c676b3684bf6296f003a21f5dade9e534eb00bc，同主机/原CIFS/任务分支；四卡仍被driver PID3225951占用，无launch/run或本任务进程。这是连续第三个目标回合确认同一外部资源缺口；可独立推进的当前阶段CPU工作已完成，本轮不重复测试、不新增方案以绕过推理证据。资源/完成/阻塞审计见resource_check_3.json。
- 当前目标状态blocked（资源原因），不是completed，也不是实验负结果。解除条件：一张实际空闲GPU或可接管且资源兼容的服务器。恢复后继续原冻结smoke→formal与真实审计，不重做prepare或已通过CPU检查；Agent收益与RL进入条件仍未验证。无任务计算/GPU等待器，无停止他人进程；未完成实验不能计入已完成阶段。

## 2026-11-04 工具接口修复候选：计算与验收完成，本阶段停止

- 完成tool_interface_repair_v1：18例旧迁移复核、两种固定接口候选、128题pilot+128题不重叠train验证、4题smoke、八条件共2048条正式记录。**两候选均未通过，不扩建教师、不做新SFT/RL**。[中文报告](tool_interface_repair_v1_report.md)，[冻结协议](tool_interface_repair_v1_protocol.md)。
- 验证集旧直答103/128题、42/64对；CLEAN直答104题/44对、工具92题/33对；GROUND直答104题/44对、工具91题/32对。工具相对自身直答配对差−17.19/−18.75个百分点，bootstrap 95%区间均低于0；可用102题上真实V3正确72/73题，均低于对应无标记副本74题。身体左召回18/32、19/32均降至8/32，不能宣称修复或Agent收益。旧pilot弱改善没有迁移。全部正式格式失败/unknown为0。
- 18例是已知结果的助手复核、非盲审，human_review=null/evidence_verified=false。原缓存query_traces按执行SHA提取：13例ok/5不可用，包含关系词丢失及保留query仍选错框的线索；未修改gold、几何或模型输入。新验证与前轮诊断源图隔离但来自历史教师train池，不能当独立泛化。
- 主机pengxingchen-91、CIFS //172.20.137.85/pengxingchen；唯一写checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024。基点61d2213，推理源码54ddd8dba40da728bf03491e0f5f0ef9c1796b9b；最终交付提交与推理源码分开，远端SHA在交付消息核实。原reward finalize_console.log/git_handoff.json两项dirty保留、不提交。
- 唯一run `artifacts/runs/20261104T151825Z_pengxingchen-91_tool_interface_repair_v1`：smoke32条/28次生成、69.767秒；formal2048条/1896次生成、1251.277秒；两者exit0，2026-11-04 15:40:26 UTC计算结束。156条不可用O精确复用T，均显式记账；无新在线后端调用。controller2615500、smoke2615505、formal2615782、CPU审计2616891均退出；任务tmux/计算/GPU等待器为0，临时HTTP关闭。GPU UUID ea3e2ac8-9b2f-b745-e664-97383baeb898已释放；未停止他人进程。
- 协议SHA41b05b936747061e3db86dffc027d39d5283e6137f872f2763ffc63456602f4f；正式raw SHA151a7ea8fb595dc507fce0d0a028d747269fa700c5beeacecb6e06392c5301cf。模型沿用Qwen3.5-4B/V640 adapter SHA876c07f38e67ca7702f121538a7a4e540d9fdf051b3beb6c3ac46399529634d3；实际Python `/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python`，PYTHONPATH导入本checkout。无安装、升级、下载；系统python缺PIL后使用已有env完成复核图。
- 验收全部通过：284项完整unittest（28.483秒）、2080条processor输入/生成token核验、403独立输入图像、112整数单元/32项bootstrap独立复算；旧pilot OLD_D/OLD_T各128题输入及输出与11月1日完全一致。Chromium256卡片/2048原文/398独立页面图像/24种过滤通过，截图已查看。证据入口 `artifacts/tool_interface_repair_v1/results/delivery_audit.json`。
- 紧凑raw/config/status、报告/指标/审计/逐题页和资源索引随Git，compact_manifest逐字SHA验证；完整run/source_snapshot、模型/原图/真实观察/环境留NAS。无标记controls PNG不入Git，由rebuild_tool_interface_repair_controls.py按bindings确定性补建，现有全部SHA核验通过。无中断工作或缺失资源，不再次启动本轮实验。
- 下一唯一建议：版本化修复V3主体/目标关系保留及候选选择，再以冻结直答/真实工具/无标记对照验证。尚未实施；候选成立后才进入另一阶段匹配Agent动态收益实验。不能靠继续提示搜索、过滤难题或直接RL把本次失败当成功。本阶段交付后停止。

## 2026-11-01 工具后左右偏移诊断：计算与验收完成，Git交付后停止

- 已完成tool_response_bias_v1：四层各16源图/128题、样本外4题smoke、五条件640条记录（540次实际生成）、独立输入/评分/区间核验、中文报告、逐题页面。结论 **C：不能宣称修复**，中性提示右侧致错21→2，但旧14题左侧纠错保留0；body左召回24/32→8/32、右12/32→32/32。中性V3比原图副本多对4题（叠图解释仅限ok），整体96/128仍未超过D97/128。[中文报告](tool_response_bias_v1_report.md)。不训练、不RL，交付后停止。
- 同主机pengxingchen-91、原CIFS，checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支research/visual-agent-rl-v1-20261024，基点be57585。原reward_pilot finalize_console.log与git_handoff.json两项dirty保留、不提交；原冻结runner/工具/协议/raw未修改。
- 正式run `artifacts/runs/20261101T070045Z_pengxingchen-91_tool_response_bias_v1_formal`，07:00:45 UTC启动/07:09:31 UTC完整结束640/640，raw SHA d080895e57ff7c112771943c08b78d946b1b58db5dbe50223e6172e440004863。smoke `artifacts/runs/20261101T070300Z_pengxingchen-91_tool_response_bias_v1_smoke`实际06:59启动、06:59:56结束（目录误写07:03已如实保留）。tmux真实命令、配置和终态保留。
- 推理PID2558972、smoke2558081、CPU收尾2560619全部成功结束且进程已消失；各CPU子阶段exit0，analysis_status=cpu_analysis_complete。无本任务计算/GPU等待器/临时HTTP服务；nvidia-smi compute列表为空，GPU已释放。推理GPU UUID72f3be6a-e5c2-ba94-bfd8-48a7658e21f2。不再次启动这些流程。
- 实际Python `/root/.cache/spatialframe/visual-agent-rl-v1-env/bin/python`，PYTHONPATH=src导入本checkout，无下载/升级。V640 adapter SHA876c07f38e67ca7702f121538a7a4e540d9fdf051b3beb6c3ac46399529634d3，加载LoRA hash核验通过。推理基点be57585不含新入口，实际源码以run/source_snapshot及config.provenance逐文件SHA为准，当前入口与snapshot一致；报告模块源码另列delivery_audit，交付提交与推理源码分开记录。
- 验收：277项完整unittest通过（23.164秒）；640条processor input_ids逐项重建、952次逻辑图像输入与T/O视觉token匹配passed；75分层整数/60项bootstrap区间/128迁移独立复算passed；Chromium128卡片/640原文面板/181独立图片解码passed、零页面错误。证据入口artifacts/tool_response_bias_v1/results/delivery_audit.json。evidence_verified=false和训练集开发暴露限制保留。
- 紧凑raw/config/status/input_audit与NAS原件逐字SHA一致，随Git；完整run/snapshot、权重、原图/实际V3及环境留NAS。resource_index.json和compact_manifest.json列身份与存储。controls PNG由重建脚本和bindings确定性生成，不随Git。最终动作仅提交本轮文件、推送任务分支、核验远端；不合并main、不force。最终远端SHA在交付消息报告。
- 下一步仅建议离线核查丢失左侧纠错及中性V3额外纠错的目标/几何；**不自动执行，等待用户检查**。

## 2026-10-31 公平教师与 Agent-v2：计算与最终验收完成，交付后停止

- 完整范围：教师2560条、两组各2560槽匹配训练、九组评价4410条、冻结32题在线检查全部成功结束；不重训、不追加搜索、不自动RL。完整中文五问结论见[本轮报告](agent_teacher_v2_report.md)，冻结条件见[协议](agent_teacher_v2_protocol.md)。
- 主要结论：严格工具纠错105/1280，可用致错205；旧65条格式失败监督中10条在公平接口下仍有机会、55条移除。Agent-v2动态配对正确旧dev52/100、新评价62/92，控制55/100、64/92；自身直答51/100、62/92，没有跨两个划分成立的工具选择收益。在线实际自主调用0，不能宣称后端执行成功。下一唯一建议为工具后回答左右偏移的诊断与修复，尚未执行；本轮到此停止。
- 最终验收：272项unittest通过（tests_final_full.log，21.394秒）；独立50单元/40比较与两组112张量核验passed；11run/7009回合/4062独有输入token重建与生成文本解码passed；教师1280卡片和评价490卡片浏览器验收passed。82份紧凑记录与NAS原件一致。证据入口`artifacts/agent_teacher_v2/results/delivery_audit.json`；不改变evidence_verified=false或历史开发暴露。
- 主机pengxingchen-91，checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支`research/visual-agent-rl-v1-20261024`，CIFS `//172.20.137.85/pengxingchen`。匹配controller2482171、续接2475089及其全部子进程均已退出，token审计2522204也已结束；无本任务计算/GPU等待器，临时HTTP服务已关闭。真实命令、GPU UUID、各终态和结束时间见delivery_audit及continuation/status.json。没有中断或缺失资源。
- 完整run仍NAS：`artifacts/runs/20261031T023535Z_pengxingchen-91_agent_teacher_v2_teacher`和`artifacts/runs/20261031T024536Z_pengxingchen-91_agent_teacher_v2_matched`。最终权重位于后者`train_A-Control/adapter`、`train_Agent-v2/adapter`；safetensors SHA分别305f50022e9434624dece59ae85cbaab537b8f569c2388dd181f75c94485a211、aa3c2bba532eaad205a310982c8037b78a3b523eda54189ee8c514e856a1227d。模型/源文件索引和compact_manifest记录完整身份与存储；权重/图片/环境不是Git资源，跨非NAS服务器需转移，不静默重训。
- 教师源码9382dbf，训练核心冻结b83155d；两组实际运行Git be6093c/59ca814，核心源SHA一致。最终交付前基点d2102493ab101c0da6bab0dcc8ac9d1b9297c2d6；交付提交与推理源码分开记录，最终远端SHA只在交付消息核实。原reward finalize_console.log/git_handoff.json保持原样、不纳入提交。最终Git动作是提交本轮成果、推送同任务分支并核实远端，不合并main。
- 已完成的验收标准：全部固定分母、真正共同初始化及权重更新、原始输入/观察/输出一致、配对主指标和区间、五问中文结论、可用逐题页、进程收尾和资源索引。没有待运行实验；后续不得把下方历史“运行中”快照当作重启指令。

### 本轮执行过程历史快照（以下不代表当前待办）

用户授权完整公平教师、两组匹配SFT、统一评价、独立核验与交付后停止，不自动RL。新命名`agent_teacher_v2`；原始要求和冻结协议在`artifacts/agent_teacher_v2/`，说明见[本轮协议](agent_teacher_v2_protocol.md)。

- checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，任务分支 `research/visual-agent-rl-v1-20261024`，主机pengxingchen-91、CIFS `//172.20.137.85/pengxingchen`。源基点5dc4cabf4d9bb21983e2790c686479620772752a，fetch远端领先/落后0/0。旧reward controller已终止，完成终态及同主机无进程核实；已有修改的finalize_console.log和未跟踪git_handoff.json原样保留，不纳入本轮提交。
- 已验证1770题885图；train1280/calibration106/dev200/new184，source_group/pair_id/imageSHA跨划分无交叉，accepted与配对结构通过。V640真实索引及adapter SHA核验，既有V3观察精确身份可重放。pip check通过，实际导入本checkout/src；未升级环境、下载或修改原checkout。
- 协议SHA `ff54e9b31506b725b5a9bbccba8a794e855722e6416a97111b5b1d81be79a60f`；全部训练/评价条件在读取本轮dev结果前冻结。不复用旧模型答案，只复用真实工具观察。严格排除D格式失败/unknown调用正例；无loss槽保留累计计数。
- 教师run `artifacts/runs/20261031T023535Z_pengxingchen-91_agent_teacher_v2_teacher`已完整完成2560条，2026-10-31 03:10:52 UTC controller exit0，旧教师worker/controller均已退出。推理源码提交9382dbf25f1f7a7f7ce8c685fc2049422bcfbebf；raw SHA `fdc69722a3d4235c010f1a3b24a709adbbdd565df57a2f281ef76a55e8aed257`，完整源码/原始run仍NAS，紧凑raw及config/status已复制`completed/teacher`并校验字节一致，索引teacher_compact_manifest.json。
- 独立教师审计passed：D强制直答1010/1280、396/640对；T固定工具913/1280、317/640对。工具可用题严格纠错105、致错205、均对516、均错68；不可用386。完整D/T交叉纠错164/致错261；两路径格式失败/unknown均0。严格调用正例105>0，按协议继续，不设额外收益门槛。两组2560保留槽中1646有效记录、914无loss槽，完全同掩码/历史，仅105个决策目标不同。
- 旧162正例保留104、去掉58、新增1；旧65格式失败不是合法内容纠错证据，不能把65条都断言为无工具机会。逐题交叉、oracle（1174/1280题、538/640对；不可部署）及body/screen/左右召回见`teacher_audit/independent.json`和中文report.md。工具后body右召回明显下降只作当前机会诊断，不据此改冻结训练。
- 教师逐题页面真实Chromium检查passed：1280卡片、1087独立图像解码、4个筛选、原文面板和零JS错误；临时127.0.0.1服务已关闭。浏览器证据在teacher_audit/browser_verification.json，页面review.html/截图review.png。

- 已实现独立匹配训练器、零贡献槽、保存重载及有依赖的smoke→正式→校准/dev/new/在线controller；训练smoke已启动，正式结果尚未产生。270项完整unittest通过（见tests_training_full.log），包括全mask不调用CE且保留累计梯度、两组掩码/目标差异、格式/unknown排除与划分泄漏注入。教师完成后先独立核查机会/数据，再启动后续，不把实现写成实验完成。
- 已补齐`agent_teacher_v2_report.py`：完成教师后从raw重新解析机会/旧162变化并核对每个训练槽；完整计算后输出三模式指标、source bootstrap、旧Agent历史参考、中文报告和原图/实际观察逐题页。独立脚本`audit_agent_teacher_v2.py`另行解析raw复算整数/CI，并逐张量比较原V640与最终adapter。272项完整unittest通过（tests_report_full.log）；教师核验已对完整结果执行，正式评价和独立全量最终核验仍未执行。
- 发现并在真实训练前修复新trainer沿用旧`output_dir`参数名的问题，入口/资源失败测试已覆盖。冻结推理核心及协议保持原SHA，不重启教师。
- 已实现服务器端续接脚本`continue_agent_teacher_v2.py`：核实同主机现存教师controller/child的命令、父子关系和启动身份，观察其终态；仅在完整成功后启动一个匹配controller，再报告/独立复算。它不占GPU等待、不重试失败任务；每阶段加载前重新检查空闲GPU。续接实际状态以`artifacts/agent_teacher_v2/continuation/status.json`为准，启动后不能再手动重复运行controller。训练源码在启动前提交，另由training_source_freeze绑定。

- 续接已实际在tmux `spatialframe-agent-teacher-v2-follow`启动，PID2475089、主机pengxingchen-91；核实正在观察原controller PID2471328/start_ticks836550205。预定唯一matched run为`artifacts/runs/20261031T024536Z_pengxingchen-91_agent_teacher_v2_matched`；教师已退出，续接启动matched controller PID2482171（同主机）。实际训练源freeze提交b83155dd500b1f72eae05da74a62251f40613085。两组8槽smoke及真实保存重载均exit0，各1次非零梯度/LR更新，初始化hash相同、各1个无loss槽实际零贡献；完整证据已复制completed/smoke_*并按smoke_compact_manifest.json绑定。A-Control正式训练已完成，Agent-v2正式训练由同一controller顺序执行（最新状态见下条及run/controller.json）；始终最多一个GPU子进程。续接源码提交e255a8fd3a6d9e9df1170c4d61a338ca6c747c61，后续实际训练源码以run/freeze和snapshot为准。不要再次启动controller。
- 已有Playwright可用；新增`check_agent_teacher_v2_page.py`，待真实页面生成后核验1280教师卡片、490评价卡片、全部图片解码、原文面板与筛选。临时HTTP服务仅127.0.0.1空闲端口，检查结束自动关闭；教师页面已执行通过，490题最终评价页面仍待结果。
- 前8条已生成教师train记录的CPU实际processor重建/生成token解码预检通过，证据`artifacts/agent_teacher_v2/token_smoke/`；未加载模型或产生新预测，不替代完整核验。新增`check_agent_teacher_v2_tokens.py`在全部计算完成后逐条解码raw、对所有独有实际图像历史重建input_ids；最终须另行在tmux运行并保存token_input_verification.json。
- 报告成本区分全部保留槽的预处理token与实际执行forward的模型输入/视觉token，记录有效监督题/记录及非零梯度/LR更新；训练GPU时间明示为实测单卡训练循环墙钟，不声称纯kernel时间。独立审计同时绑定各阶段源码freeze并从V640原始adapter重建共同初始化hash。
- 教师补充题型×gold左右×工具可用性分层已独立生成：105严格调用正例全部left（body84/screen21）；可用205致错中right200/left5。实际预测left由D497增至T906，unavailable亦出现偏移；不能仅归因于几何定位质量，工具后消息/回答接口贡献未分离。此为报告分层，不改变教师/训练方案或原始预测。页面明确区分external_forced与autonomous以及实际请求数；更新版1280卡片/1087图片浏览器复验及272项完整测试通过（tests_strata_full.log）。
- A-Control正式训练已完整完成并由controller记录exit0：2560槽/320名义更新、320非零梯度/319非零LR有效更新、1646有效记录、19752目标token，训练循环3103.043秒、峰值11528370176 bytes。原V640实际初始化和保存权重核验passed，最终adapter SHA `305f50022e9434624dece59ae85cbaab537b8f569c2388dd181f75c94485a211`；完整权重在matched run/train_A-Control/adapter，紧凑JSON/steps已归档completed/train_A-Control并绑定control_compact_manifest.json。阶段272项完整unittest通过（tests_control_complete_full.log）；未评价，不由loss推断准确率。
- Agent-v2正式训练已启动，主机pengxingchen-91、worker PID2497629、GPU UUIDd1dfbcd1-99f5-e9ba-f62f-b2b50e596c95，原A-Control worker已退出。两组实际初始化hash均77047d01161b3472ad0a05acc46c4411d875398695000458281f3559ddfe6e0e，分别重新加载原V640，未继承smoke或控制组权重。训练核心冻结b83155d，运行Git分别be6093c/59ca814（报告/产物提交不同，训练核心SHA全部一致）；证据formal_initialization_match.json。最终全量独立权重审计仍待两组和评价完成。
- Agent-v2正式训练已完整完成，controller记录exit0且原worker2497629退出：2560槽/320名义更新、320非零梯度/319非零LR有效更新、1646有效记录、19227目标token，训练循环3051.590秒、峰值11528370176 bytes。共同V640初始化及保存权重核验passed，参数L1变化1583.261580；最终adapter SHA `aa3c2bba532eaad205a310982c8037b78a3b523eda54189ee8c514e856a1227d`，权重仍在matched run/train_Agent-v2/adapter，紧凑记录及agent_compact_manifest.json已归档。控制器已启动eval_calibration_V640，worker2507477、GPU UUID72f3be6a-e5c2-ba94-bfd8-48a7658e21f2；评价和全量独立审计尚未完成，不由训练loss推断收益。本训练里程碑272项完整unittest通过（tests_matched_training_full.log，19.982秒）。
- 下一步：继续观察同一个matched controller完成两组smoke/正式训练、校准→dev→new与在线32题；完成最终页面、全量token输入重建、独立整数/权重核验、中文报告及最终全套测试/Git交付。不得再次启动controller或重训追分。训练源码提交与最终交付提交分别记录。历史资料保留，下方旧状态不代表本轮状态。

## 2026-10-30 准确率优先奖励对照：已完成

本轮用户授权离线诊断及一次小规模R-cost/R-acc，不授权继续正式训练。controller已退出，阶段终态 `compute_complete`；各组真实完成/失败见 `/root/nas/spatialframe_tasks/visual-agent-rl-v1/artifacts/runs/20261030T124558Z_pengxingchen-91_reward_pilot/status.json`。报告见[奖励对照报告](reward_pilot_v1_report.md)。

- 任务分支 `research/visual-agent-rl-v1-20261024`；主机 `pengxingchen-91`；本轮源身份见冻结 `artifacts/reward_pilot_v1/protocol.json` 与各source_snapshot。
- 32源图64训练题，53源图106校准题；两组均从同一已验收Agent独立初始化。数据保持历史开发暴露及evidence_verified=false；未下载数据、未新增dev推理。
- 完成状态 `complete`；完整unittest通过=True；逐题图像可解码=True。模型/完整raw仅NAS；紧凑产物和来源按本任务索引保存。
- 本轮停止；下一项只建议、不自动执行。测试/资源/报告缺项必须先如实处理，未运行不计负结果，不续用部分训练权重。
- Git推送与远端SHA记录在 `artifacts/reward_pilot_v1/git_handoff.json`（本机运行后记录），不得把NAS可见当Git备份。


## 2026-10-30 当前阶段：准确率优先奖励诊断与64题小规模对照

用户已授权本轮完整执行：旧正式实验收口、离线奖励/教师诊断、R-cost/R-acc各16步及53对校准评价，最后交付停止。不扩大数据，不写论文，不新增dev推理，不自动追加正式训练。

- checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支 `research/visual-agent-rl-v1-20261024`，主机pengxingchen-91。同任务旧计算及原CLI任务已结束、开始前工作区干净；其他服务不改动。
- 旧正式run九阶段均exit0。已生成4410主单元＋490锚点报告；独立复算50分层单元/40比较全部一致；浏览器490卡片、400图片、16筛选通过。旧formal最终accept现已passed（所有missing为空），方法/进程/测试绑定及5120轨迹、103528个SFT微步核验通过。
- 离线诊断：旧教师162正例中97来自内容错误、65来自格式失败；912个混合动作组中576全对、48全错、288对错混合。原扣分对全对混合组产生反调用优势。采样调用率首32步233/512、末32步101/512，与最终贪心零调用需分别解释。
- 新协议 `artifacts/reward_pilot_v1/protocol.json` 已冻结：upper/lower各16源图、共64题，seed20260920；与106题校准按source_group/pair_id/imageSHA隔离。两组共同Agent独立起点，16步/256轨迹，warmup2/末步LR0（15非零步），只变扣分0.02或0。2步smoke用同数值路径与真实缓存，正式重新初始化。
- 原 `pipeline_training.py` 未改；新增reward_pilot独立入口，沿用精确prefix生成/评分/反向。GPU阶段最多一张、无长等待；总训练8h（含smoke）、评价1h；超时只终止自己新建的进程组并保留部分结果。
- 5项针对测试及263项完整unittest通过（23.362秒）；此后新增离线审计/收尾脚本将在交付前再完整检查。新短训练已于2026-10-30 12:45:58 UTC在tmux `spatialframe-reward-pilot`启动：controller PID2451689、smoke PID2451696，GPU UUID72f3be6a-e5c2-ba94-bfd8-48a7658e21f2；run为 `artifacts/runs/20261030T124558Z_pengxingchen-91_reward_pilot`。这些PID仅定位历史，当前完成状态必须读launch/run/status，不可据此kill。训练源提交256720c，完整源码身份见各snapshot及pilot协议。
- 运行入口 `python -m mirrorframe.reward_pilot controller`；tmux中独立于SSH执行，launch保存run/PID/host。结束后CPU脚本负责报告核验、测试、文档及当前分支push/远端SHA；失败如实记录，不重启训练。
- 逐题旧页面 `artifacts/visual_agent_rl_v1/results/review.html`；本轮页面完成后在 `artifacts/reward_pilot_v1/results/review.html`。全部模型/完整run保留NAS，紧凑raw/协议/报告随Git，evidence_verified=false。

以下原10月28日“仍运行”条目是历史快照，不代表当前状态。

## 当前阶段：单次V3 Pipeline正式SFT-Control运行中，尚未交付（2026-10-28）

本轮用户附件已授权连续完成方法、在线入口、公平直答、一次GRPO及同起点墙钟匹配SFT、完整评价与交付；取消尚未开始的论文稿/投稿/综述，第二阶段身份绑定暂不执行。完整任务保存在 `artifacts/visual_agent_rl_v1/user_request.txt`。以下历史阶段的停止要求已由本轮明确授权解除，不重训已有SFT。

- **工作区与所有权：** 主机pengxingchen-91，同CIFS `//172.20.137.85/pengxingchen`，独立checkout `/root/nas/spatialframe_tasks/visual-agent-rl-v1`，分支 `research/visual-agent-rl-v1-20261024`；上阶段起点验收提交 `0a24632684c4aa3cdac526038c43e8740dd83ea6`，origin原GitHub。历史checkout和原仓库无关dirty文件保持只读。当前正式计算仍在此主机运行，继续检查同一run，不重复启动；跨服务器操作前按迁移指南确认拥有主机上的真实进程终态。
- **已完成工程/接口：** 统一online/replay/evaluate/live/rl/sft/report/accept入口、依赖controller、方法定义与手册。1770题/885图、Agent adapter与旧工具首次校验通过，32 train题及train顺序已冻结。12条接口smoke、两检查点各12条保存重载均通过；独立重建processor输入/生成token与工具/V3 SHA通过。单题 `20261024T084759Z_pengxingchen-91_pipeline_online` 只给image/question/checkpoint，实际自主请求1、后端3调用、0缓存，V3进入最终回答；21生成token、3图像编码、端到端20.574880秒（另model load22.692552秒）。详见online_cli/independent_audit.json，精确源码以各source_snapshot为准。
- **已完成训练smoke：** `20261024T081041Z_pengxingchen-91_pipeline_smoke` 的RL为8题×4=32轨迹、528生成token、2次非零梯度/非零LR更新，workflow1496.976348秒；采样/old误差0、初始ref/old误差0，第二步mean KL0.0001919206，两个零方差题组保留。14次自主实际请求（9ok/5unavailable）、35后端调用，零缓存；参考hash不变。RL/SFT共同Agent独立起点，112/112语言LoRA张量各自改变，L1为1.0141914657/0.7527684754；SFT16微步/2更新、30.486139秒。保存重载与独立审计通过，证据在 `artifacts/visual_agent_rl_v1/smoke_exact_prefix/`。这些不是正式结果。
- **数值选择与失败保留：** 初始整段BF16评分与采样有约0.057/0.063 logprob差，FP32头后续仍差0.035，均未采用。逐prefix路径已验证完全对齐。后续固定pad/逐位置输出头有限探针的6段概率/因果误差0，但gradient相对L2 1.92%/1.69%、AdamW更新量差13.07%/6.46%，未过预登记阈值，候选拒绝。正式保持BF16无cache逐token前向/立即反向；完整失败与probe保留，不放宽门槛。首次tmux PYTHONPATH、强制prefix多模态mask、参考adapter载入精度修复也保留原失败。
- **唯一正式运行：** `artifacts/runs/20261024T085010Z_pengxingchen-91_pipeline_formal`，主机pengxingchen-91，tmux `spatialframe-rl-formal`，controller PID1277191；阶段/子进程身份以run内`status.json`和主机命令核对。实际推理/训练源提交 `9d7565f0be7b6582c9eab22af46f6f540f2fa050`，已推送核对；身份/命令见`artifacts/visual_agent_rl_v1/launch_formal.json`与run/config。formal_freeze已绑定核心代码，冻结训练/推理核心未改。
后台交接快照（2026-10-28）：SFT optimizer_step=6603，workflow=106726.12秒/登记预算207716.89秒（51.38%）；worker PID1942071仍由controller PID1277191管理，run status为running/sft，SFT status为training。主机pengxingchen-91上的tmux会话spatialframe-rl-formal仍存在，pane PID为1277191；tmux list-clients为空，当前没有连接客户端，SSH断开不会结束该pane或训练。没有向训练/controller发送信号，也未干预其他用户进程。按登记预算估算SFT尚需约28小时；随后约3920个新评价单元和192个真实在线调用粗估24–35小时，再加报告、复算、页面/测试/验收和Git交付约2–6小时。总剩余粗估约2.3–3天，考虑执行速度及资源波动对外按2–4天安排；待SFT、评价和controller结束后统一检查，不做实时轮询。
- **Git交接：** 本次progress更新已本地提交 `adbcb41c9e8f99b35828eed38e82bd0b0ca7b1e0`。对origin的push在SSH `git-receive-pack`阶段超过2分钟无响应；已终止本轮启动的两条push/SSH进程，正式训练未受影响。最后远端核验SHA仍为 `25b1205d81dbdd2c9e22215249ff034fd89f31db`，故本地交接提交尚未推送；重连后先核验状态，再push当前分支并核实远端SHA。另有主机上非本轮启动的git fetch仍在运行，未干预。
- **检查与验收实现：** 最后代码变更后258项完整unittest通过（21.413秒），记录tests_acceptance.log/tests_final.json及源文件SHA；新增11项targeted通过，两份真实reload raw经过加强后的绑定校验。最终accept核对训练/预算/完整主表来源与checkpoint、独立复算、浏览器、测试和进程证据，缺项返回not_complete。正式运行中实测返回not_complete；不会重写freeze。当前不存在最终报告/最终验收通过的事实。
- **资源与保存：** 本机任务venv `/root/.cache/spatialframe/visual-agent-rl-v1-env` 继承既有spatialframe依赖，pip check通过，共享Conda未升级。原模型/图片/自动缓存复用，身份以protocol/model_index映射为准；Agent adapter SHA `fd5748b326f43fdc4490fd129eee6991e9501659fab25ff9124161087a43dbe3`。紧凑smoke/失败/raw/协议/测试/审计随Git，权重、完整run、图像与环境仍NAS/本机。正式controller活动日志仅本地，未当不可变证据提交；旧smoke/probe/单题/test进程已退出。当前正式controller/SFT-Control仍运行，仅使用一张GPU，无GPU等待器。controller在tmux服务器端运行且当前无客户端连接。用户准备断开SSH；保持pane和GPU任务不变，待run全部阶段结束后再统一检查。无训练恢复支持，不能中断后声称无损恢复。
- **下一动作与验收条件：** 保持这一个正式run，让SFT-Control按登记墙钟预算完成；不实时轮询。用户重连/全部阶段结束后，先核对tmux、controller终态和GPU，再统一检查controller随后依序执行的三checkpoint×三模式完整评价（主表4410＋V640锚点490，Agent旧980仅身份一致复用）和三checkpoint固定32题真实在线。完成后生成报告、独立全量复算与中文分析、回环页面/全部图片验证、权重/成本/方法审计、最终进程退出与GPU释放，accept通过再交付并推送核实SHA。若controller失败，保留原失败和部分产物，先查原因；不得重复已完成训练或拼接不同推理run。当前阶段未完成。

以下为历史已完成记录，不覆盖本轮当前状态。

## 当前阶段：V640→V3选择性Agent已完成并验收，停止供结果检查

用户授权的教师、一次SFT、六组2940正式评价、真实工具检查、报告及验收已完成；本轮不启动RL。[中文完整报告](visual_agent_sft_v1_report.md)，[验收](../artifacts/visual_agent_sft_v1/acceptance.json)，[模型索引](../artifacts/visual_agent_sft_v1/model_index.json)。

- **结论：** 正式缓存评价Agent自主请求198/490（40.41%，原V640为0），旧dev DYNAMIC/FIXED为150/151题、58/61对；新评价152/150题、66/63对。动态对固定的配对区间均跨0，未证明稳定优越或等效。相对原V640动态，新评价多对13题/14对，旧dev多对5题/5对；没有额外SFT控制，不归因于动作监督独有作用。
- **负结果与边界：** Agent C0有115个禁用路径下仍输出locate的违例，严格计错、没有派发工具；动态对C0的大分差主要包含接口效应。DYNAMIC身体右召回及旧dev追加20子集退化。少请求59.59%，但模型组件时间较FIXED增加26.96%，未证明整体更省。最终固定4题真实检查自主调用0，强制4请求/12后端调用；不冒称观察到真实自主后端执行。数据保持evidence_verified=false，全部开发实验。
- **教师与训练：** 1280题×2教师回答；Nc162/Nd1118，65个正动作来自C0格式失败。2560监督回合、320名义/319非零LR更新，一次正式训练从原V640同LoRA开始，112/112张量改变。正式训练5168.911秒，峰值11535536128字节，参数L1变化1669.2999。最终adapter文件SHA `fd5748b326f43fdc4490fd129eee6991e9501659fab25ff9124161087a43dbe3`；路径为初始run的training/adapter，不使用smoke权重。
- **实际run：** 初始 `20261023T130735Z_pengxingchen-91_visual_agent_sft_v1` 完成6依赖阶段，首个评价在GPU检查退出，0回答/无raw；第一次续接 `20261023T152444Z_pengxingchen-91_visual_agent_eval_v1` 因CIFS不支持symlink在设置阶段失败，无推理。失败完整保留在runs及紧凑failures。最终评价run `20261023T152950Z_pengxingchen-91_visual_agent_eval_v1` 用带SHA的dependency_paths.json引用6完整依赖，完整重启评价而非恢复/拼接，不重训。
- **身份：** 独立checkout `/root/nas/spatialframe_tasks/visual-agent-sft-v1`，分支 `research/visual-agent-sft-v1-20261023`，资源基点 `0634ae0d3598043e3e6149e0ad66369f8e6d41c2`。主机pengxingchen-91，同CIFS `//172.20.137.85/pengxingchen`；原仓库及资源checkout只读。实际训练源码commit fc8d512、V640评价c1e0822、Agent评价d24d3c3、最终live bce96a2，精确身份以各config/source_snapshot SHA为准；15冻结核心模块始终一致。交接提交不替代运行源码。
- **验收：** 247项完整unittest通过（23.017秒）；独立CPU严格重解析2940raw，30分层单元/35比较及源图bootstrap复算全一致；初始化/更新/保存、loss mask、失败路径、预算、真实工具和成本核验通过。浏览器490卡片、96筛选组合、400唯一图片及原文展示通过，截图已查看。完整步骤/命令见launch、各config、tests及acceptance，不重跑已完成实验。
- **资源：** 紧凑raw/配置/steps/协议/指标/页面/审计随Git；权重、完整run/source_snapshot、图像和真实cache仍在NAS。base为Qwen3.5-4B revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a，可按固定版本下载；最终adapter不可由base下载替代，无NAS时必须另行转移并核验，不静默重训。Conda spatialframe未升级。本轮没有optimizer断点可声称无损训练恢复。
- **进程交接：** 原controller1177639/训练1190360、新controller1214154、评价1214231/1220772、live1229285及report/tests均已在所属主机结束，两个任务tmux会话自然退出；这些PID仅作历史定位，不能作后续kill目标。无本任务GPU等待，GPU0 UUID `GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2` 在验收时无compute进程。只读HTTP PID1229786保留，回环入口 `http://127.0.0.1:8777/visual-agent-sft-v1/artifacts/visual_agent_sft_v1/results/review.html`；其他服务/进程未动。
- **当前交付：** 最终运行终态保留compute_complete_acceptance_pending作为原controller记录，实际最终完成由acceptance与delivery确认；不回写原失败/中间快照。最终远程SHA在交付消息核验，不做自引用提交。任务改动随本分支交付，不合并main；原checkout无关改动保持原样。
- **下一动作及标准：** 用户先检查本轮结果，再按实施计划1C冻结同一Agent起点的RL与追加SFT唯一对照、奖励/预算与真实工具执行方案；所需权重/数据/缓存已列在模型索引和报告。当前不启动、不将1C标完成。身体身份绑定仍为第二阶段，后置不执行。

以下为既有阶段的历史完成记录，不覆盖以上当前状态。

## 六组视觉辅助SFT主干已完成并通过验收（2026-10-23）

- **当前结论：** 六组真实训练、19单元/9310回答、统一报告和独立验收全部完成。[中文报告](visual_sft_v1_report.md)。扩容相对重复训练在新增内部评价有收益，旧dev未同步改善；没有证明视觉训练稳定优于原图训练、纯视觉稳定优于文字或标记越多越好。继续第一阶段，下一项收敛到选择性调用Agent，本轮没有启动Agent/RL。
- **主结果：** V640/V2相对Repeat/V2，新增评价150/184题、62/92对 vs137/184题、49/92对，配对差+14.13pp、探索性区间[+4.35,+23.91]pp；旧dev141/200题、52/100对 vs142/200题、54/100对，配对差−2pp、区间[−10,+6]pp。V640/C0→V3旧dev143→145题、53→53对，新增144→150题、57→62对，配对区间均跨0。全部负结果和旧/新增分层保留。
- **数据/训练：** 用户批量确认版本已接收640训练源图与92新内部评价，旧53校准/100dev不变；逐项人审回执未补造，evidence_verified=false。六组同base独立初始化，14080微步/1760名义更新/1754非零LR，真实保存权重验证全部passed；训练阶段累计7.127小时，不冒称在线延迟或同计算量。
- **验收：** 226项完整unittest通过（17.644秒）；独立子agent严格复算9310raw、父对比57个划分整数单元全一致，格式失败0、缓存答案不符0。12份快照各83模块与记录SHA一致，共同核心模块及Python/依赖/模型元数据一致。490卡片/1715唯一图片/16筛选与raw展开通过，无页面错误；六verification.json复算前后SHA相同。证据为artifacts/visual_sft_v1/acceptance.json及独立审计、重写保护记录。
- **产物与查看：** 完整run保留在launch.output；六组紧凑raw/steps/config/manifest、指标、报告、页面与日志在artifacts/visual_sft_v1，权重路径/完整SHA见model_index.json，权重和完整source_snapshot仍在NAS、不进入普通Git。统一入口http://127.0.0.1:8776/artifacts/visual_sft_v1/index.html；逐题页位于results/review.html。重定位页面及新入口另做浏览器核验，结果见portable_browser.json；用户SSH转发未验证。
- **进程与交接：** 所属主机pengxingchen-91、同CIFS NAS；训练/评价/controller/worker/报告/测试均正常结束，tmux会话自然退出，无占卡或GPU等待，只读8776服务保留。他人会话/进程及原checkout无关改动未动。任务分支research/visual-assistance-prep-20261019，不合并main；交接提交不替代实际运行源码，实际身份以各run的source_snapshot/SHA为准，最终远程SHA仅在交付消息核实。
- **下一唯一主任务：** 用预登记V640 final训练真实轨迹SFT Agent，优先直接回答/一次V3两类动作。冻结校准排序候选V3/V1保留，V1仅互补纠错1题而致错4题，先不扩大主动作集。只用640训练源图生成轨迹，再统一C0/FIXED/DYNAMIC；之后才是同起点RL与追加SFT。此为下一阶段计划，当前六组已收口，不自动启动。第二阶段身体身份绑定继续后置。
- **明确未运行：** 可选审核几何校准诊断至多212回答未运行、训练集全量反事实机会统计未运行；本轮动作排序仅用校准。Agent/RL、独立新来源final及论文创新性验证尚未完成，不将这些计作本阶段成果。

### 本轮执行过程（历史快照，以以上验收结论为准）


- 用户本轮明确确认“人工已经核查完毕，数据确认无误”，授权接收新增数据、继续六组训练和统一评价、使用空闲GPU及子agent/tmux，阶段完毕后验收。该新授权替代历史“停止等待人审/不启动训练”的当前状态；历史记录保留。
- 接收依据为用户批量确认原文，保存在`data/annotations/visual_questions_v2/revisions/user_confirmed_20261023/user_confirmation.json`。没有收到逐图回执，不补造逐图检查人/时刻；individual human_review保持null，批次接收依据与逐项审查状态分开。evidence_verified=false及开发实验边界保留。
- 正式已接收训练640源图、新内部评价92源图（上50/下42）；旧53校准、100dev不变。问题/标签/自动观察未变，仅新增接收版本和对应accepted映射。六组14080序列、1760名义更新、19单元9310正式回答分母不变。
- 子agent训练/评价入口已交付并集成；新增5项训练、4项评价及1项调度测试通过。独立第三agent全量审计14080任务、标签/问题/图像/顺序和接收依据通过。140processor mask/56meta目标检查完成。完整unittest安排在本阶段全部实验与报告结束后自动运行，再验收，不将启动当完成。
- 真实GPU1 smoke完成8微批/1非零LR更新，16.2057秒、峰值10.33GB、参数L1变化29.8781；保存权重独立重算通过。smoke输出在runner checkout `artifacts/runs/20261023T050811Z_pengxingchen-91_visual_sft_V320_smoke_gpu1`，紧凑证据在`artifacts/visual_sft_v1/smoke`。首次GPU0被他人占用而安全拒绝，失败记录保留，未动他人进程。正式训练不使用smoke adapter。
- 正式计算已在tmux `spatialframe-visual-sft-20261023`启动，主机pengxingchen-91；controller PID1142077，workers1142082/1142083，初始训练V640 PID1142085、R640 PID1142084已核实存活。GPU1 UUID GPU-d1dfbcd1-99f5-e9ba-f62f-b2b50e596c95（prep checkout：V640/D640/V320）；GPU2 UUID GPU-ea3e2ac8-9b2f-b745-e664-97383baeb898（runner checkout：R640/T640/V320-Repeat）。每组独立输出，先训练再对应评价；失败保留并继续其他独立组，全部完成才生成全19单元报告和完整测试。
- 唯一当前运行入口`artifacts/visual_sft_v1/launch.json`；NAS输出`/root/nas/spatialframe_tasks/visual-assistance-prep/artifacts/runs/20261023T051123Z_pengxingchen-91_visual_sft_v1`。controller.log、stage_status.json、worker_0/1.json及每组training/evaluation/raw为权威状态。tmux与Python不依赖本地SSH，勿重复启动；续接先核实真实进程和各状态，不凭旧PID终止。当前仍为运行中，目标14080微步/1760名义更新/9310回答尚未宣称完成。
- 训练/评价模块与测试分别由子agent提交6db2c46/0afe2d2，主任务集成代码源59a6d95、runner源18a55ed；每次计算保存实际source_snapshot，launcher SHA与资源/输入路径绑定launch.json。原checkout只读，旧review_service.log未跟踪保留。后续验收需核对六最终adapter、实际更新、完整raw/分母/成本/图页和最终全套测试；阶段完成前不启动Agent/RL下一轮。

- **运行中续接补充：** 最终验收脚本`PYTHONPATH=src /opt/conda/envs/spatialframe/bin/python scripts/check_visual_sft_delivery.py`已集成，新增3项相关测试通过。实际`--preflight`验证既有Chromium/8776服务可用；仅进程局部加入已缓存浏览器动态库路径，环境/训练配置未改。正式模式对当前running状态拒绝，不会把准备/运行状态标为验收完成。测试日志解析已用历史209项真实日志验证，允许OK后的缓冲stdout且拒绝失败/多个总结。
- **下一验收动作：** controller与各实际进程终态后，核对六组训练与评价记录，再运行上述脚本；运行前后记录六个training/verification.json的SHA，因为复用verify生成器会同内容重写验证记录。独立浏览器验收覆盖490卡片、全部图像解码、筛选与raw展开，脚本通过后再写综合中文报告/进度、提交推送并核实远程。当前仍等待已有计算，未重启、调参或增加实验组。

- **首批训练里程碑（2026-10-23，06:34 UTC前已核实）：** V640与R640正式训练均已完成2560微步/320名义更新/319非零LR更新，保存adapter权重的run内独立复算记录均passed，初始化LoRA SHA一致。两个初始训练进程1142085/1142084已结束；新评价进程V640 PID1148164、R640 PID1147894已按真实cmdline核实存活，读取各自最终adapter，在GPU1/2运行既定3430/980条回答。当前完整六组尚未完成，不报告临时准确率或最终验收；后续D640/V320与T640/Repeat仍由现有controller自动安排。各评价status与raw为实时依据，勿按旧PID重新启动训练。

- **R640全流程已完成、其余继续：** R640评价980条完整退出0，独立核对raw SHA、无重复的490题×C0/V2、最终adapter身份及256输出token预算一致；未据此比较分数或改训练方案。完整训练/评价紧凑记录已逐字复制到`artifacts/visual_sft_v1/completed/R640/`，manifest绑定原始NAS位置与SHA，仍标记stage_acceptance_pending。T640已自动在GPU2启动（Python1148934，经实际cmdline核实）；V640评价Python1148164继续，实际进度看各status/raw。六组整体验收仍未开始。

- **V640全流程已完成、D640已自动启动：** V640评价3430条完整退出0，独立核对490题×七表示、raw SHA、无重复、最终adapter身份及256输出token上限一致；紧凑训练/评价记录已逐字备份`artifacts/visual_sft_v1/completed/V640/`，仍stage_acceptance_pending。当前V640/R640共两组完整，D640训练Python1151214已按真实cmdline核实存活并完成首次更新；T640训练Python1148934继续。未根据已产生回答修改方案，也未报告临时分数；最终19单元/六组验收继续等待全部完成。


- **本轮结果核查：** `artifacts/visual_sft_v1/progress_review_20261023.json`记录本次只读审计。对V640/R640/T640共27项紧凑文件逐一复算SHA，与原run及manifest一致；5880回答无重复、严格raw重解析与缓存解析一致，输出均不超过256token。三组初始化SHA一致，各2560微步/320名义更新/319非零LR更新，既有保存权重验证passed。T640紧凑原始记录已加入completed目录，准确率留待全19单元统一报告，不按中间结果调方案。
- **后处理功能修正：** 集成994c095，将独立整数复算中的JSON对象与数组严格区分，避免格式失败数组被误计正确；主C0解析器和模型输出未改，不需重跑模型。5项相关CPU测试通过（2.071秒，含临时合成19单元报告）；不是本轮真实整体验收。最终完整unittest仍按controller安排在全部报告生成后执行。
- **下一执行顺序：** 先让既有队列完成D640/V320-Repeat/V320及各自评价；随后统一生成9310回答的中文报告/区间/成本与逐题页，执行完整测试和独立验收。再按既定计划仅用train/校准收敛至多两种动作，以预登记V640推进真实轨迹SFT Agent；Agent之后才是同起点RL与追加SFT主对照。没有新增数据、种子、模型或身体身份支线。本次不启动Agent/RL；未生成acceptance.json，不把运行正常等同于实验全部完成。

- **最终报告/来源核验补齐：** 静态审查发现报告未输出设计已登记的V640内T→V2、V2→V3、V3→V4、V2→VT，现已补入同一CPU配对统计，复用19单元raw，不新增推理或改变协议。最终验收加入逐run source_snapshot与provenance.source_sha256核对，并比较公共核心模块；现有9份各83模块全部匹配，见source_review_20261023.json。Git source_commit因resource-root切换可能不是模块所在checkout的HEAD，原值保留，以快照SHA作为执行代码身份。9项相关CPU测试通过（2.101秒）；完整unittest仍待本阶段统一报告后执行。成本表将summary.input_tokens明确记为前缀输入（含视觉），不重复加视觉token。


- **D640全流程完成：** 1470条回答覆盖490题×C0/V2/V3，worker记录exit0，raw SHA、无重复、严格重解析、256输出token上限及最终adapter哈希一致；2560微步/320名义更新/319非零LR，初始化LoRA SHA与V640一致，既有保存权重验证passed。9项紧凑文件逐字备份到`artifacts/visual_sft_v1/completed/D640/`并再次核对源/副本SHA（7740355字节，不含权重/快照）；manifest继续标记stage_acceptance_pending。D640训练4510.0459秒，不能据此推断在线延迟。V320自动接续，无重跑、调参或新增工具执行。现等待V320与Repeat完成，再统一报告和最终验收。


- **实际渲染点数分布已补齐：** 已登记的报告项现使用view元数据而非raw pose可用点计数，按split/execution_key将1770题去重为885源执行，283失败保留0点；old/new train、校准、旧dev、新评价V3实际点数均值依次为7.2531/7.1781/5.8679/6.7900/6.4348（包含失败），V4点位与V3一致，另列边数分布。SVG/PNG及输入/生成器SHA在rendered_geometry/，已查看图像；仅表示实际提供的观察，不是定位正确率或回答增益。2项相关CPU测试通过；独立绘图缓存12包/12项活动依赖核对通过，仅绘图子进程使用，未改共享训练环境、旧缓存或模型输入；没有新的模型/工具调用。最终完整unittest仍在阶段报告后执行。


- **V320正式训练完成，评价接续：** 实际训练2343.5775秒，监督10240/前缀输入385756（含视觉227800）token，峰值10408545792字节；实际参数L1变化3257.7967，run内保存权重独立验证passed，未使用smoke或其他组adapter。旧训练进程1156966已自然结束，新评价1159527读取本组最终adapter。V320-Repeat继续既定第二遍训练；没有重启或追加组。五组完整训练/四组完整评价不等于整阶段完成。


- **V320全流程完成、六组训练核对通过：** V320评价980条exit0，490题×C0/V2，无重复，严格raw重解析/256token预算与最终adapter SHA一致；9项紧凑记录逐字备份completed/V320（4260634字节），仍标记stage_acceptance_pending。Repeat完成2560微步/320名义更新/319非零LR，训练4641.6819秒、真实保存权重验证passed，与其余五组共同初始化一致；已自动进入980条评价。原训练1154954已自然结束，新评价1160369；V320旧评价1159527也已正常结束，不以旧PID重启。正式六组完整评价后才生成统一报告/完整测试，再独立验收。

## 最新复核与下一阶段（2026-10-21）

- **结论：** e6381b2交付的自动准备工作通过本轮独立复核；继续第一阶段视觉辅助主线，下一里程碑是既定六组正式SFT与统一评价，不再重开工具覆盖优化、预标注或表示搜索。本轮用户只要求核查与计划，没有启动训练、检测、模型回答或RL。
- **核验范围：** 独立核对交付manifest全部968项SHA，1770题/885执行的逐题映射与完整配对、source_group划分隔离、工具状态、14080训练预览的标签/划分及已接收清单、21组成员。全部一致；重新抽核10个固定执行的70张PNG，剩余图像沿用已绑定的6195图全量审计；读取209项完整测试通过日志，未重复运行测试。紧凑记录见`artifacts/visual_questions_v2_parent_review/audit.json`。
- **已验证事实与边界：** 实际工具1204/1770题ok，566失败保留；602可用源图中601确实增加V3点位对应的像素信息。120条smoke各模式20条、记录格式失败0；独立严格JSON解析覆盖100条非DYNAMIC最终输出，DYNAMIC动作格式沿用原审计。自主调用0、指定调用20。查看首张两例原图/实际观察联系图，确认宽目标框、偏移点及托盘手误定位等质量风险；不是新的人审或定位正确率估计。没有新的准确率增益证据。
- **真实缺口：** 新train320/新评价92仍待接收，实际人审0、新增接收0；原21组抽检要求来自AGENTS.md，不能以助手查看冒充人审。正式训练当前仍320源图。训练准备仅验证140个实际processor mask和56个meta LoRA目标，未执行反向传播或实际权重更新；下一执行阶段需复用既有训练器补运行入口及小型真实训练smoke。
- **下一次执行顺序：** 原21组真实回执与局部修订→冻结实际训练/评价清单→六组独立base训练→既定19单元评价→按校准结果给出至多两种Agent动作。等待回执期间可独立实现/检查runner，下一次授权训练后V320及V320-Repeat可先执行，不让新增数据接收阻塞旧数据组；四个640组必须使用实际已接收数据。缺8张评价不再补凑，92是候选上限而非已接收数。完整目标1760名义更新、9310回答，详见实施计划。
- **交接身份：** 同主机pengxingchen-91、同CIFS NAS；任务分支research/visual-assistance-prep-20261019，复核前HEAD及实际远程SHA均为e6381b2c7a66c02be88ec21ed91a64c2f7dfa49d。无本任务计算进程，8776只读服务继续存在，两页面本地HTTP200，未验证用户SSH转发。原checkout/depthlm.pdf和历史raw、清单、缓存未改；未跟踪旧review_service.log保留。本轮仅文档/审计记录，提交与远程核实在交付消息报告。

## 当前交付：正式问题与真实观察、训练准备自动工作已完成（2026-10-20）

用途与下一步：先查看[完整中文报告](visual_questions_v2_report.md)，由用户检查结果并按原21组提交真实人工回执。本阶段交付后停止；不自动启动六组正式训练、全量回答评价、RL，不重做629预标注或已完成模型smoke。

- **结果：** 1770正式中文题、885执行缓存、6195七表示图通过全量审计；工具1204题ok/566失败，均保留真实成本。602可用源图中V2→V3有1例仅两参考点、没有额外点，真实保留。固定新train10图/20题已实际查看，120条回答smoke：0自主/20指定实时调用、0格式失败；不是准确率收益或独立人审证据。
- **接收与训练：** 新train320和新评价92（上50/下42）全部待接收；真实人审0、批准组0、新增接收0，正式训练仍旧320源图。原21组页面导出/导入、错误扩审和修订入口完成；合成回执已丢弃。六组14080任务/1760目标更新、19单元/9310目标回答准备通过，实际接收清单分开保存；640组正式检查拒绝不足分母。140真实mask与56meta LoRA目标通过，未训练。
- **验收：** 全套unittest209项通过（12.365秒）；浏览器通过1770题/120smoke、21组、6225唯一图片及全部筛选，无页面错误。输入/旧raw保存审计复用绑定原始身份；最终证据见artifacts/visual_questions_v2及delivery_manifest.json。最终代码确定后只执行此次完整unittest，未重复大权重核验。
- **计算身份：** 工具smoke源2eb5610、回答smoke源a9cb373、旧全量工具源d5c5583。用户暂停时1370题、Python1020883/会话12069按已核实身份SIGINT退出130，原run/日志/部分映射保留。用户重新激活后685完整缓存通过核验，新run `20261020T150047Z_pengxingchen-91_formal_question_tools_all_c9f14b31`源685d94c、Python1052061/会话65265正常exit0，仅新增200执行补齐400题。原暂停元数据不改写为完成。
- **进程与页面：** 所有任务计算和验收进程均已退出，无GPU等待；回答GPU0已释放。只读服务1002502保留，绑定127.0.0.1:8776，页面位于`artifacts/visual_questions_v2/review.html`与`observations.html`；未验证用户侧转发。其他用户进程未动，旧review_service.log保持NAS未跟踪。
- **工作区与Git：** 主机pengxingchen-91，同CIFS `//172.20.137.85/pengxingchen`，checkout `/root/nas/spatialframe_tasks/visual-assistance-prep`，分支`research/visual-assistance-prep-20261019`；交付前实现/交接28080be已核实远程。本次完整交付提交/远程SHA在交付消息核实，不自引用回写。原checkout及depthlm.pdf未改，不合并main。
- **保存位置：** 正式输入在data/annotations/visual_questions_v2；紧凑执行/raw/清单/页面/审计和索引随Git。PNG在artifacts/tool_views/visual_questions_v2，完整run与中断部分映射在artifacts/runs，均留NAS；权重/初始adapter仍按原resource_map.json，完整路径和SHA见run_index.json及delivery_manifest。中断在途单次调用无完整计时，未编造成本；可核算的完整组件调用含实时smoke共2152次。
- **下一动作与验收条件：** 等用户结果检查及原21组真实抽检回执；错误扩审原组、必要修订/顺序替补后，按真实接收数重算正式分母。问题修改只补相关身份缓存，标签修改不重复定位。没有真实回执时不把新增候选计入正式训练，不因缺人审重做已完成自动工作。本阶段没有未完成自动计算或遗留等待者。

## 历史复核：准备阶段已复核（2026-10-20，已进入上述执行阶段）

- **复核结论：** 部分完成，继续第一阶段主线，暂不启动六组训练。[独立复核与执行计划](visual_assistance_prep_v1_review.md)，紧凑检查见`artifacts/visual_assistance_prep_v1_parent_review/audit.json`。本轮仅只读记录/代码审查和CPU解析检查，无检测器、回答模型、训练或新下载。
- **实数核验：** 629处理、412有效待抽检（新train320、新内部评价92）、正式新增接收0、21组抽检；629条工具记录全部失败，3774辅助表示回退、七图哈希逐源相同。独立核对19项清单/保留输入SHA、计数与隔离、180条raw/重解析历史一致性、抽样21张缓存哈希；复用既有全量图片审计及197项测试通过日志。两张审核叠图的助手查看不作为人审批准。
- **关键修正：** 原工具缓存读取英文源问题，但`supervision.pair_questions`已有中文正式问题。新增train640题用未改v3做CPU检查，540允许、100拒绝（主体结构86、类别12、否定2）；84.375%仅解析允许率。下一步先导出问题级白名单并接通工具，不先新建英文解析或翻译系统。旧11条裸文本right格式失败据实保留，最终代码已改为严格C0解析。
- **下一步顺序：** 正式问题与监督分离导出→新增train真实工具smoke/自动观察缓存→原21组抽检及实际接收→六组配置与分母冻结。独立工具工作不等待回执；正式训练仍需真实接收。按现有92对新评价准备，保留50上肢/42下肢并分层报告，缺8不再单独阻塞；最终数量以接收为准。完整目标下19单元评价由9614改为9310条，训练仍1760名义更新。
- **工作区／保存：** 同主机pengxingchen-91、同CIFS NAS；当前checkout`/root/nas/spatialframe_tasks/visual-assistance-prep`、分支`research/visual-assistance-prep-20261019`。审查源`4401d61e1220e7fba48b5d100fc32e6a7dc033b2`已远程核实，origin/main仍901bb16。十个原计算PID均不存在，只读页面PID1002502保留；未跟踪review_service.log原样保留，不纳入提交。新报告/记录/计划随任务分支推送，最终SHA在交付消息核实，不合并main。历史run/权重位置及推理源码仍按原交接保存。

- **远程同步未完成：** 本次审查提交已保存在本地；向同一任务分支正常推送时，SSH 22端口两次连接超时、443端口一次连接超时，未强推、未改远端地址或降低主机校验。最新审查文档/紧凑记录尚无GitHub备份，最后核实远程任务分支仍4401d61。下一会话先保留本地提交并补推本任务分支，再核实远程SHA；NAS可见不代表同步成功。

## 上一步交付摘要（历史，当前待办以上方复核为准）

- **阶段与边界：** 用户授权的扩标、同源七表示与真实工具闭环可自动部分完成；[完整中文报告](visual_assistance_prep_v1_report.md)。本次交付后停止，等待用户结果检查及真实人工抽检，不自动进入六组训练、全量评价或RL。未下载数据/权重，未改变共享环境，原checkout及用户depthlm.pdf保持只读。
- **数据实际结果：** 冻结1794候选，顺序处理629张（首批420＋替补153/41/6/7/2），实际预标注、初查及逐点复核各629；最终叠图追加审计50。有效待抽检412（train上160/下160，内部评价上50/下42），排除153、缺必要参考48、画面歧义16。评价下肢83张队列已耗尽，缺8，不跨划分。旧320 main train、53校准及100dev原样保留；正式新增接收0，尚未扩成640正式训练对。
- **抽检与证据：** `data/annotations/visual_assistance_prep_v1/delivery_manifest.json`绑定最终数据/监督/审核/实际视图SHA；`delivery_spotcheck_plan.json`对412有效记录每20条抽1含尾组，共21组，seed20261005。处理全集32组计划另外保留。人工回执/组批准均空，evidence_verified=false；任何错误扩审整组。629条逐点记录和50条最终审计保留追加修正来源，不能替代人工。
- **真实工具和smoke：** 新增629条原英文问题均query_unavailable、0下游检测/姿态调用，4403表示保留原图回退及真实成本；不能称作可用标记资产。旧train固定10源图/20题，180实际回答；中文缓存工具12可用/8查询失败，密集点9–12。自主调用0，指定实时20（12可用/8失败）。原raw保留，严格C0重解析仍11格式失败，不重跑；未在校准/dev/新评价预测答案，未宣称准确率收益。
- **验收：** 独立新增审计通过4403图像及476条未排除几何记录的一致性、输入隔离/顺序/哈希/接收状态；旧smoke140视图/180raw审计复用。首次人物框审计失败保留，依据实际图修正后全量通过。最终unittest197项通过（13.466秒，`tests_delivery.log`）。真实Chromium验证629候选/180smoke、全部5筛选、5831个唯一图片解码，无页面错误、未提交回执；见`browser_check.json/png`。
- **页面与进程：** `http://127.0.0.1:8776/artifacts/visual_assistance_prep_v1/review.html`仅绑定本机，保留只读服务PID1002502（`review_service.json`）；未验证外部端口转发。`process_audit.json`于2026-10-20T03:59:48Z核查全部10个实际计算PID均不存在、无本任务计算/等卡进程、nvidia-smi无计算进程。未停止他人进程，旧服务未动。
- **Git／主机／源码：** 主机pengxingchen-91，CIFS `//172.20.137.85/pengxingchen`；独立checkout `/root/nas/spatialframe_tasks/visual-assistance-prep`，分支`research/visual-assistance-prep-20261019`；任务基线901bb16，交付前源码cd7346c及本次最终改动。真实推理源码分别为初标8cd6e64、工具cb1522a、模型619b03e、替补001 fc12214、002–005 cd7346c，完整run/输入快照和SHA在`artifacts/visual_assistance_prep_v1/run_index.json`及各run，不混同最终交接提交。源码和紧凑交付记录随提交；仍在追加的`artifacts/visual_assistance_prep_v1/review_service.log`仅留NAS未跟踪，不代表未完成计算。最终远程SHA只在交付消息核实，不回写自引用。
- **资源与复现：** `resource_map.json`和`smoke_protocol.json`记录Base `/root/nas/model/Qwen3.5-4B`及历史initial assisted adapter身份，已核SHA不重复加载大模型。仅使用GPU0 UUID GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2。紧凑raw/报告/HTML/索引随Git，生成图在任务`artifacts/tool_views/visual_assistance_prep_v1/`，完整run在任务`artifacts/runs/`，权重仍在资源映射所指NAS路径；跨服务器须保持或转移这些资源，不能仅靠Git恢复权重。
- **下一动作与验收条件：** 用户检查报告和21组抽检项，错误扩审、真实记录人审与组批准；再决定英文查询覆盖修复及内部评价缺8时的协议范围。缺人工接收、英文自动观察不可用、评价未满三项仍不满足六组训练条件。本阶段没有未完成的自动计算或暂停中的作业，不重启旧实验，不擅自追加后续阶段。以下为历史设计/过程，不代表当前待办。

## 当前交接摘要：视觉辅助扩标与受控训练设计完成，尚未运行（2026-10-19）

- **最新用户范围：** 先阅读DepthLM附件并设计一轮适量扩标、视觉/文字提示与标记密度实验；本次仅设计，未启动扩标、工具/模型推理、训练或GPU等待。第一阶段Agent/RL论文优先、第二阶段身体身份绑定后置不变。
- **设计交付：** [实验设计](visual_assistance_scaling_v1_design.md)包含四项：数据与同源多视图、表示/密度对照、六组数据量与表示训练、复用raw选择Agent动作。计划320→640对训练＋新增100对冻结内部评价；6次LoRA训练、1760名义更新、19个评价单元（目标数据完整时9614条正式回答），不做全笛卡尔积或无限追加。全部为计划量，不是实际完成数。
- **实际核查：** reserve_queue共1794个唯一源图（train1623、val171），与现有已接收473源图无source_group交集；原仓库及本checkout的对应图文件均存在。只核对库存/存在性，未重新哈希、标注或证明事件级独立。未来无需下载新图即可尝试本轮扩标，质量仍以实际接收为准。
- **论文事实：** 附件15页，arXiv:2509.25413v2，SHA256 `42bf93ea43488dc104d21be7a43aa0f609ea1e269328f0ac675bf00b0bbbebb8`；视觉标记优于文字坐标的结论有任务边界，图像多样性与单图标注密度须分离，论文并未证明RL优于SFT。论文引用、项目证据和新假设在设计中分开。附件仅只读，原checkout新增的用户`depthlm.pdf`未提交/移动。
- **续接入口：** 按[实施计划](implementation_plan.md)先做版本化数据准备与1A自动几何/多视图闭环smoke；新标注沿用既有每20条抽1及有错扩审，原数据/来源不重写。协议及数据接收后再训练。本次不把设计或候选库存当实验完成，新增100对也是同语料内部评价。
- **工作区与保存：** 主机pengxingchen-91，同CIFS NAS，`/root/nas/spatialframe_tasks/occlusion-main`，分支`research/occlusion-main-20261019`，文档基点`f84ed2a608bf8044a76d91e3aa8d6086ad3754b0`；原checkout只读。历史run/权重未变，未新建计算进程/服务。PDF读取依赖仅安装于`/tmp/spatialframe_pdf_reader_20261019`，未改变共享Conda训练环境；解析文本在/tmp，无新增模型/数据下载。
- **检查与Git：** 文档链接、计划数字、历史进度保留和diff检查；纯文档不运行unittest。正常提交推送并核实远程SHA，结果在最终消息记录。旧实验运行源码仍以原protocol/source_snapshot为准。

## 上次已完成：主线重排与两阶段计划（历史）

- **用户已确认优先级：** 第一阶段完成视觉标记／结构化视觉辅助→自动工具Agent→强化学习→论文材料；第二阶段再研究身体身份绑定的新方法和机制。[现行实施计划](implementation_plan.md)是唯一任务顺序，1A闭环、1B轨迹SFT、1C RL与主干对照、1D论文收口。
- **本次已完成／未运行：** 保存全部既有进度，归档旧计划、重写两阶段路线、同步协议适用范围与文件索引；纯文档变更，未改代码/数据/模型，未启动工具、训练、推理或新下载，不新增实验成绩。旧的独立裁剪建议与暂停RL仅保留为历史决定，当前裁剪归入视觉辅助工具，RL为第一阶段计划任务。
- **下一续接只执行1A：** 复用v3查询、真实定位/标记/裁剪与轨迹循环，核查已验收权重身份，冻结最小动作和观察接口，完成main train小型真实闭环smoke；交付调用/失败路径、原始轨迹、资源映射及运行入口。不要直接重做遮挡/身份消融或启动全量RL，也不以先获得正向dev结果为准入门槛。
- **证据与保存：** 既有raw、审核记录、报告和run均保留；辅助来源`evidence_verified=false`与历史开发暴露不变，全部权重/完整run仍按各报告保存在NAS，未把NAS保存冒称Git备份。旧计划见[归档](archive/implementation_plan_through_20261019.md)，历史研究建议不覆盖本次用户决策。
- **当前工作区／身份：** `/root/nas/spatialframe_tasks/occlusion-main`，分支`research/occlusion-main-20261019`，主机`pengxingchen-91`，CIFS NAS `//172.20.137.85/pengxingchen`；本次文档基点`89d4b692bacc27a5a97f09cacb84cf30531dd806`。原`/root/nas/spatialframe`保持`01a3306`只读旧快照。上一阶段计算已退出；本次无新计算/等卡进程，不改旧页面服务。历史推理源码仍以原protocol/source_snapshot为准。
- **交付检查：** 执行文档相对链接、归档正文保留、Git diff及变更范围检查；本轮仅文档，不重复187项既有unittest或模型实验。任务提交正常推送并核对远程，最终SHA及推送结果在交付消息记录；无未运行实验冒充完成。

## 最近完成实验：固定A遮挡诊断（历史事实保留）

- **2026-10-19固定A视觉证据诊断完整交付：** 仅复用原数据/权重，12条训练smoke和536条正式遮挡推理均成功；旧C0 306条严格身份复用，无新训练或下载。新checkout `/root/nas/spatialframe_tasks/occlusion-main`，分支research/occlusion-main-20261019，基点3b3574a，原checkout/旧任务只读。见[中文报告](occlusion_v1_report.md)。
- **真实结果：** 匹配dev176题/88对，C0/TARGET/BACKGROUND正确120/105/118，配对45/37/42。主单题BG−TARGET +7.39pp、source_group2000次bootstrap区间[0.57,14.77]pp；配对+5.68pp区间[-3.41,15.91]pp。body正确52/49/52，screen68/56/66；body额外下降区间跨零，不能认定身体绑定，也不能仅凭分组区间断言两组效应差异显著。
- **覆盖与协议：** 校准46/53对、dev88/100对可用（旧68/80、新20/20），共268题；19源图无合格背景，两种遮挡均不推理、不回退，不计模型错。全量C0校准76/106、dev142/200；匹配C0不能与全量成绩混比。固定128灰值/同面积/原尺寸、pair共享位置、背景避开指定主体与目标，272张实际PNG像素及独立全整数位置枚举通过。保持辅助来源evidence_verified=false与历史暴露开发边界。
- **验收：** 187项完整unittest通过12.208秒；独立核验536新raw＋306 C0、四划分整数/侧别/配对/转移/区间、权重/环境/源码快照/输入身份通过。真实Chromium核验306题卡、842图片、60种筛选与raw展开通过。证据artifacts/occlusion_v1/independent_audit.json、browser.json、tests_delivery.log、delivery.json。
- **运行及保存：** 主机pengxingchen-91、原CIFS NAS，唯一GPU0 UUID GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2；smoke PID884727、正式PID884973与顺序任务均退出，tmux已结束，sequence_exit_code=0，无占卡/等卡。推理源码2b41b6d及实际run/source_snapshot；正式run 20261019T061547Z_pengxingchen-91_occlusion_evaluation_bcdc9806，smoke 20261019T061458Z_pengxingchen-91_occlusion_smoke_15b2444e，完整run/派生PNG在本checkout NAS，旧A adapter仍identity-main只读复用。紧凑raw/协议/页面/报告/审计随Git。CPU准备prompt接口错误于冻结前修复，失败目录保留，无失败模型运行。
- **页面和交接：** http://127.0.0.1:8775/occlusion_v1/results/review.html ，只读服务PID885724仅回环，客户端SSH转发未核验；旧服务未改。完成审查后正常推任务分支及main，远程SHA在最终消息核实，不回写自引用提交。
- **当时的下一步建议（已被上方主线重排替代）：** 继续视觉证据/主体关联方向，暂停堆监督字段/双题/GRPO；唯一建议是固定A的主体＋目标联合裁剪收益测试，复用旧ZR几何但裁原图（历史ZR裁叠图），不搜索参数或训练。本轮未启动，细节见implementation_plan与报告。

## 前阶段完成交接（历史）


- **2026-10-17 同图双参照系实验完成：** PAIR/REPEAT两组真实smoke、独立base正式训练各1280微步/160更新（159非零LR）、各306题统一C0评价均完成，无未运行组。[中文报告](frame_pair_v1_report.md)。dev REPEAT142/200题、53/100对；PAIR144/200题、54/100对；主差+1pp，source_group配对2000次bootstrap区间[-6,+7]pp，seed20260920。纠错9/致错7，body62→62、screen80→82；身体左27/52→30/52，右35/48→32/48。尚不能确认稳定收益或结构绑定。
- **分层与解释：** 校准配对28→32/53、旧dev42→45/80、新dev11→9/20；same14→12/36、opposite39→42/64。每原题监督3次/每输出位置1次，实际assistant目标长度相同；逐例prefix可不同但总和相同，各组监督17280/前缀539614/视觉227800/答案值1920token。teacher forcing允许REPEAT复制前一个gold，测试的是双问题整体干预，评价单题独立没有配对答案。来源、evidence_verified=false、单种子/历史暴露开发边界不变。
- **验收与运行：** 最终完整177项unittest通过15.149秒；报告器复算612raw、12划分、训练步骤/token/权重/初始化通过。主机pengxingchen-91同NAS；冻结前授权改用唯一GPU1 UUIDd1dfbcd1…，6阶段全部exit0，无失败重跑。训练/评价/顺序进程均退出，tmux frame-pair已结束，不留占卡/等卡。协议SHA0cd36e6a…，源身份由协议与run/source_snapshot保存，最终交接提交不替代运行源码。
- **交接：** 本checkout frame-pair-main，分支research/frame-pair-main-20261017，基点4a7fcdc；权重与完整run仅本checkout NAS artifacts/runs，精确路径/SHA见报告与run_index，紧凑raw/步骤/协议/指标/自含HTML随Git。results/review.html已生成，未新开服务，父独立审计、统一浏览器检查及集成已完成；无自动下一轮实验或新下载。独立集成交付结果见下文，科研上暂不扩SFT或GRPO。

- **父集成验收完成：** 独立复算612raw、12子集、两组2560步、权重/初始化/输入身份及source_group区间通过；合并43项产物与冻结源码/数据SHA一致。完整183项unittest通过（13.376秒）。真实Chromium核验本轮306题与历史200题、506图片、21项筛选及raw展开通过；首次缺浏览器动态库路径的启动失败已记录，复用本机缓存依赖后通过，未升级环境。见[综合报告](frame_pair_integration_v1_report.md)及artifacts/frame_pair_integration_v1/delivery.json。
- **交接目录与状态：** 父目录/root/nas/spatialframe_tasks/frame-pair-integration，分支research/frame-pair-integration-20261017；子分支c27718d0b53778c096362ef2b20577f0e927feef已远程核实，子会话在推送后因额度退出，父完成集成交付，无重跑或产物丢失。原checkout和旧集成只读。六阶段PID834592/834903/835158/837354/838947/839374均退出，序列exit0，tmux frame-pair已结束，无计算/等卡/GPU驻留。
- **统一查看入口：** http://127.0.0.1:8774/frame_pair_integration_v1/index.html ，只读服务PID842173绑定127.0.0.1，不改旧服务；服务器浏览器通过，客户端SSH转发未核验。所有新增完整权重仍只在frame-pair-main/artifacts/runs的NAS，compact raw/报告/协议/页面/审计随Git。正常合入最新main并推送，最终远程SHA在交付消息核实，不进行自引用提交。
- **科研决策与下一步：** 调整研究推进重点，暂不继续堆监督字段/双题或启动GRPO。下一唯一建议是固定已有A模型，比较目标遮挡与等面积背景遮挡，诊断目标视觉证据依赖；仅用现有数据、不训练。本轮未启动后续实验，具体顺序见implementation_plan。

## 前一已完成阶段（历史记录）


- **匹配监督、CPU诊断及最终集成验收已完成。** 用户授权子会话自主执行，继续使用原数据/权重，无新数据或人工审批前置要求。匹配分支`074649c9579841c01f486440b0911c9b54b4454c`、CPU诊断分支`a99c0d86990254cc2cc4c4751be2bda8e68f3d56`均干净并已远程核实。父集成目录`/root/nas/spatialframe_tasks/identity-match-integration`，分支`research/identity-match-integration-20261016`；原checkout保留只读旧快照。
- **真实结果与判断：** dev M_REP142/200题、51/100对；M_ID145/200题、53/100对。主差+2pp，source_group配对bootstrap 2000次、seed20260920区间[-3,+7]pp；body61→66、screen81→79。尚不能确认稳定总体收益，不作结构绑定或独立泛化声明。见[综合报告](identity_match_integration_v1_report.md)、[主实验报告](identity_match_v1_report.md)、[CPU诊断](identity_diagnosis_v1_report.md)。辅助来源及evidence_verified=false保留。
- **训练及评价身份：** 两组分别从同一基础模型独立初始化；各1280微步、160名义更新（159非零LR）、监督68982/前缀544476/视觉227800token。206条状态目标不同，输入/提示/结构/长度匹配。训练分别2596.35/2855.77秒，各306题评价，共612raw完整。正式协议SHA0977521d05d39b04931e3920527034ed5aa0b23b63b33cfa929aaa5d486c6dea；实际推理源由protocol和run/source_snapshot固定，交接提交不是推理源提交。
- **独立核验：** 父审计612raw、12子集、真实步数/顺序/初始化/权重/输入及侧别/转移/成组区间全部通过。CPU诊断另严格重算1224raw和12子集。子分支最终测试分别161项、163项通过；父6项审计测试通过。集成最终173项完整unittest通过（12.758秒），统一Chromium核验506图卡/图片、21项筛选和raw展开通过；无页面错误。审计证据在`artifacts/identity_match_integration_v1/`，统一页面`index.html`已链接两项逐题页。
- **进程与资源：** 主机pengxingchen-91、NAS源//172.20.137.85/pengxingchen。正式两组使用GPU0 UUID GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2，初期GPU1被占的加载前失败及旧协议保留，版本化资源适配未改数据或训练条件。任务顺序运行器和训练/评价PID795921/795923/796175/799633/802701/803200均退出，tmux identity-match会话消失，sequence_exit_code=0；无本任务GPU驻留或等待器，未动他人进程。
- **存储与Git：** 精确权重路径/SHA见主实验run_index和training索引，完整run/权重在identity-match/artifacts/runs，仅NAS保存，不进入普通Git。紧凑raw/steps/报告/页面/协议/独立审计随Git。父clone历史损坏pack已用一致原blob恢复、重打包并fsck通过，坏pack保留在.git/recovery，原checkout未修改。SSH偶发超时的推送已正常重试，不force-push。公共文档冲突已按最终事实解决，合并后的产物/冻结源/数据/协议哈希再次核对通过。最终提交正常合入最新main并推送，远程SHA核实在交付消息记录，不做自引用提交。
- **下一步边界：** 统一查看入口 http://127.0.0.1:8773/identity_match_integration_v1/index.html ，只读服务PID804357仅绑定回环；服务器浏览器验收通过，客户端SSH转发尚未核验。本阶段不再启动计算。唯一后续建议为同图双参照系对比监督与等量答案重复的公平对照，详见实施计划；仅建议，未自动启动，不新增下载、多种子或GRPO。

## 历史交接记录（不覆盖当前状态）

- **2026-10-16 两主干实验与集成交付完成：** A工具分支0e8084ce71d1cb9e2b5caf8874b88bf11103af41、B身份分支5e706995f6df9dd3189397d607d05dac5becda96均已推送核实，正常merge进入research/integration-20261016（合并基点eeaeb83）；[中文综合报告](parallel_main_v1_report.md)、[工具原报告](tool_main_v1_report.md)、[身份原报告](identity_ablation_v1_report.md)及全部raw保留。工具dev C0/OLD_CT/NEW_CT正确141/134/143、配对53/49/54；身份BASE/A/G/I正确103/142/144/144、配对26/55/53/53。新工具相对原图配对+1pp区间[-6,+8]pp；I−G配对0pp区间[-5,+5]pp。两任务起点/视图不同，禁止跨任务分数因果归因，evidence_verified=false。
- **验收：** 根执行方独立严格重算2142条raw整数、配对、侧别和转移，B同初始化/实际顺序/1280步与160名义更新（159非零LR）/token/adapter核验通过；A108回退逐字等同C0。合并raw/协议/冻结源码哈希一致；最终157项unittest通过12.106秒。统一Chromium检查612题、1224图、两页筛选/raw展开和入口链接通过，476张A缩略图复制后逐图SHA一致。详见artifacts/parallel_main_v1/delivery.json及审计/浏览器记录；未重跑模型或改raw。
- **运行身份／资源：** pengxingchen-91、同NAS //172.20.137.85/pengxingchen。断线接管起点0d698c7，B原七阶段全部exit0，无中断恢复、无重复启动。A/B所有工具/训练/推理/等卡均已退出，无GPU驻留；只读HTTP8770恢复后PID789348（原776940自行消失，原因未知，未发kill）、8771 PID786831、统一8772 PID788090，均回环绑定；旧8765/8766未动。入口http://127.0.0.1:8772/parallel_main_v1/index.html；本机检查通过，不声称客户端转发已验证。
- **源码／存储／Git：** 本地集成源为eeaeb83加delivery列明的最终脚本SHA；推理仍以两任务protocol源码SHA与run/source_snapshot为准，后续交接提交不是推理源提交。权重/完整run仅在tool-main和identity-main各自artifacts/runs，精确路径/哈希见原报告及run_index；模型只读复用。紧凑raw/steps/报告/审计/身份自含HTML随Git，A缩略图为已核验的可再生NAS忽略文件。正常把含最新main的integration HEAD推送至origin/main和任务分支，最终远程SHA在交付消息核实，不自引用回写；原/root/nas/spatialframe checkout保留01a3306只读快照，不强行更新其本地main。直接SSH临时不通后仅本任务Git改走既有7897代理，未改共享代理。
- **后续边界：** 本轮已结束，无未运行组、部分run、缺失依赖或后台等待。下一唯一建议是新来源冻结评价上的身份内容vs等长重复答案监督匹配对照；仅建议，未获本轮启动授权，不自动采集新数据/多种子/九组/GRPO/调参。断线提示与脚本保留为历史接管入口，当前状态以本页为准；最终答复及执行日志在/root/nas/spatialframe_tasks/disconnect_handoff_20261016/，final.txt由启动脚本保存。

- **2026-10-15 查询语义审查与最小工具修复准备交付：** 按用户本轮授权完成40/40原图及28可用自动叠图的助手视觉审查，第一遍先冻结后关联历史统计；新增独立v2适配器/最小定位入口与640训练题CPU逐项比较。新来源仅库存准备，接受0/80图，正式9组未运行。[中文报告](query_repair_v2_report.md)，[更新协议](../configs/query_repair_v2_protocol.json)，紧凑证据artifacts/query_repair_v2/。
- **授权与发现：** 本次诊断用assistant_visual_review替代待人工逐图确认，原因是继续语义诊断而不等待人工逐例输入；human_review=null、evidence_verified=false，历史接收与未来抽检/独立final要求不变。40图中助手判断29遗漏限定、7误译、4基本保留；36查询问题/2查询基本保留但后端失败/3几何看似合理但下游错/21至少一项不确定，标签可重叠且非因果。第一遍已见progress整体统计但未看逐例答案/审核框，限制已写入冻结记录。
- **实现与局限：** fixed_tools.py哈希不变；v2最长物体匹配、末尾部位解析、可表达的动作/服饰/人物限定与显式失败，保留原转换和拒绝原因。640题仅40可表达、600明确unavailable（6.25%查询覆盖，非检测准确率）；14否定题全部拒绝。没有新工具/模型推理，不证明修复收益、不按旧dev调参。
- **数据实际状态：** 9个公开文件候选已取许可元数据；4图下载且SHA1核验，4图HTTP429失败，1视频未取。已查看4图，1后脑特写排除，3仅候选。对5470历史图片完成精确/镜像dHash初筛，无阈值内重合，但原始来源/事件/视频及裁剪关系未核清，全部未接收。四格仍各缺20图，未来批次每20条人工抽检及出错扩审不变。
- **验收与资源：** conda run -n spatialframe python -m unittest discover -s tests -v 全套145项通过（13.894秒），新增9项相关测试先通过；旧/新流程AST仅查询预检差异，旧审计哈希/640条复算/40图冻结与链接检查见delivery.json。环境未改，无需安装/重新下载模型；无GPU使用、GPU等待、训练或旧实验重跑。CPU审计、公开图片采集、渲染和测试进程均已退出，未动他人进程或既有服务。
- **Git／身份／保存：** 同主机pengxingchen-91、同CIFS源//172.20.137.85/pengxingchen、main接管；上轮明确完成且起始工作区干净，首次检查起点3a3d2ab11988e10bc6cade9e96fe8143b96fe6d4；交付核对发现另有用户取消GPU驻留的后续提交bdca9de3ce5bf092348bd0623be5879cd4ea8c00（23:06），已完整保留，本轮实现提交以它为父提交；其改动仅驻留记录/文档，不改变查询源码或输入。本阶段实际源码是查询代码基点+delivery所列新文件SHA，不冒称基点包含新适配器；没有新推理源提交。CPU run ID 20261015T151111Z_pengxingchen-91_query_repair_cpu；采集run 20261015T151255Z_pengxingchen-91_source_inventory，4原图缓存位于artifacts/runs同名目录，可按库存URL/SHA重取；8叠图位于artifacts/tool_views/query_review_v2，可按生成器重建；紧凑证据/源码/协议/报告随Git，无新增transfer-required权重。最终提交与远程SHA只在交付消息核实。
- **下一唯一优先动作：** 补齐可证明来源隔离的新源候选、按四格80图/160题设计标注接收。验收须含来源/视频/近重复连通排除、清楚题意/身份/几何、真实人工组抽检及哈希清单。随后才补齐九组runner/真实定位smoke/执行锁并安排评价；本轮不自动启动。没有中断运行或后台等待任务。以下均为历史交接，不再代表当前待办。

- **GPU驻留已取消（2026-10-15T15:05:42Z）：** 用户要求释放占卡。同主机pengxingchen-91核查原PID655778已不存在、会话75789终态exit137，nvidia-smi中原驻留PID545299也已消失；实际退出时间及原因未知，未发送kill信号，旧run/status.json的holding为过期状态。当前gpu_hold.json已据实更新，后续不自动重启驻留。其他GPU进程与8765／8766页面服务未动。本次起始main提交3a3d2ab、工作区干净；仅更新状态／交接文档，无新计算任务，既有审计与下一阶段计划不变。历史completion_audit.json保留交付时快照，不代表此次更新后的状态文件哈希。

- **2026-10-15 查询语义／工具机会审计计算交付：** 用户已授权实施研究调整计划，本轮按一个阶段完成640条main train／320源图的查询复算、严格raw重解析、四格机会统计、历史动作核对和源图哈希检查；生成固定种子40源图盲查页，实际人工检查仍0/40，实验1尚有人工部分未完成。[中文审计报告](query_opportunity_audit_v1_report.md)，紧凑证据artifacts/query_opportunity_audit_v1/；实验2仅设计冻结，80新来源数据清单／实现运行锁未就绪，不启动模型实验，不拿旧dev替代。
- **新事实：** 训练C0/ST正确480/456，纠错56／致错80；工具ok时45纠错／63致错，unavailable时11／17。45正动作中body28、screen17；语义缺陷不等于已证明修复收益。否定丢失7源图、球拍映射ball 13源图；词法标记可重叠、未作独立人工错误率。目标框与辅助审核框IoU≥.5为152/464，仅一致性非独立定位准确率。
- **验收与资源：** 136项全套测试通过（10.908秒），独立raw四格计数与输入／输出哈希检查通过；真实Chromium解码40图、28可用工具叠图及合成表单导出通过，合成导出已丢弃，人工状态不变。首次浏览器缺libnspr4，复用既有依赖目录后通过，无依赖安装。沿用仓库8765服务：[盲查入口](http://127.0.0.1:8765/artifacts/query_opportunity_audit_v1/blind_review.html)，不代表用户SSH转发已验证。未创建模型、工具或等卡进程；本次CPU审计／浏览器／测试均退出，未动旧服务及GPU驻留。
- **Git／身份／保存：** 同主机pengxingchen-91、原CIFS NAS、main接管，起始5c7429a与origin/main一致、原工作区干净且历史任务已完成。审计ID20261015T141302Z_pengxingchen-91_query_audit；实际新生成器／输入／产物哈希见manifest，最终交付文件哈希见delivery.json。模型／adapter身份继承trajectory训练协议，没有新模型推理源提交；本阶段代码、报告、协议、原始紧凑审计及盲查页均随Git，原图复用仓库文件，没有新增transfer-required权重。交付提交及远程核实SHA在交付消息报告，不自引用回写。
- **下一动作与验收：** 完成40图实际人工盲查并保存提交，未检查保持null；可以独立继续实验2新来源库存／许可／去重准备及新版本查询适配器实现。后续模型运行前按configs/query_repair_v1_protocol.json冻结新来源清单与源码/输入/工具/模型身份，测试否定/物体/失败回退/无gold隔离，通过全套测试再执行9组。GRPO／动物扩展／大模型扫描暂缓。以下为历史交接，不再代表当前待办。

- **2026-10-15 两阶段已完成，等待用户查看结果：** 第一阶段14候选输入／提示搜索、第二阶段真实轨迹SFT和等步数追加SFT对照，三检查点完整校准／dev、独立raw与指标审计、助手退化案例审查、实际按需接口及在线页均已交付。最终中文报告：[trajectory_sft_v1_report.md](trajectory_sft_v1_report.md)，第一阶段：[input_search_v1_report.md](input_search_v1_report.md)。最终要求映射及证据哈希见artifacts/trajectory_sft_v1/completion_audit.json（15项通过），四例助手审查见assistant_review.json；129项全套测试通过，无后续代码变更。
- **当前结论与边界：** 审核CR 157/200，原initial C0 141/200，自动ST 136/200。新policy C0/FIXED/DYNAMIC为145/144/142，control C0/ST/DYNAMIC为142/141/130；policy动态在校准和dev均零调用，身体左召回40.4%，没有证明有效的动态工具增益。全部负结果和格式失败保留；不据dev再选提示／调参／重训。单种子、同语料历史暴露和机器辅助来源不构成独立final；本次未启动GRPO。
- **在线入口与现存进程：** http://127.0.0.1:8766/input-search/index.html 和 http://127.0.0.1:8766/trajectory/index.html，沿用已有SSH8766转发，浏览器检查通过，图片懒加载／原始记录点击才加载。主机pengxingchen-91，服务PID317264，目录/tmp/spatialframe-online-review。所有本任务训练／teacher／评价／live进程均已退出；仅按用户授权继续保留GPU0驻留PID655778／会话75789，UUID GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2，身份gpu_hold.json，非独占锁。跨主机接管仍须核对实际NAS、进程身份与持卡状态，不按历史PID停止进程。
- **Git与资源交接：** 分支main；文档收尾前源码7b74c45，最终交接提交及远程SHA在交付消息报告。实际policy/control训练源分别e923144/17a6d3d，dev源c40890f/99a5aa2，真实功能检查源39973aa；完整run/source_snapshot、权重及图像保留NAS artifacts/runs，精确路径／哈希见training_*、results_*与各launch。紧凑raw、报告、审计、HTML及截图进入Git，权重／完整run不进入普通Git。没有中断的模型作业或等待GPU的进程，也没有当前缺失依赖。
- **下一动作：** 用户在线检查两阶段结果；后续若继续研究，按报告末尾建议先冻结新的训练／校准方案与新来源评价，不把当前dev当调参集，不自动开启第三阶段。未来扩充仍每20条随机抽检1条、尾组也抽、出错扩审整组，并分别保留实际人工检查与组批准来源。以下为阶段过程记录，旧“尚未完成／启动中”不代表当前状态。

- **交付前全套测试通过：** 在732cc20源码运行conda run --no-capture-output -n spatialframe python -m unittest discover -s tests -v，129项全部通过（10.854秒，delivery_tests.log），无后续代码修改时复用该检查。在线页与真实运行证据已推送并实际核实远程732cc20。模型计算均结束，GPU0驻留655778／75789继续保留。剩余退化案例助手审查、最终中文报告和完整交付审计；不把测试通过或页面可用当作两阶段目标已完成。

- **三条真实功能检查与在线页浏览器验收完成：** 真实运行源码39973aa及各run/source_snapshot，policy answer run 20261015T112315Z_pengxingchen-91_trajectory_live_policy_answer；control locate run 20261015T112429Z_pengxingchen-91_trajectory_live_control_locate；control answer run 20261015T112520Z_pengxingchen-91_trajectory_live_control_answer，均主机pengxingchen-91、GPU0、exit0且Python已退出。初次顺序启动器84581在policy成功后因GPU利用率读数100%／显存520 MiB停止于control启动前；确认读数归零后仅启动未运行的两例（会话61190 exit0），没有重跑已完成样例。三例原始回答与校准重放逐字一致，control locate实际执行3次底层调用，观察／置信度／调用结果（除计时）／两种渲染哈希一致，详见live_trained_verification.json与live_{policy_answer,control_locate,control_answer}/；实际墙钟分别1.5507/19.6761/1.5306秒，仅功能检查非基准。policy校准无locate样例，不能声称已展示新策略主动调用。在线页http://127.0.0.1:8766/trajectory/index.html（仍需已有SSH8766转发）已生成并通过真实Chromium：200卡片、12汇总行、178图片全部解码、检查点／对照／分类筛选、3次展开才加载raw、前阶段链接通过；browser_verification.json/png与online_review.json保存证据，仅服务器本地检查，不代表客户端转发已核验。服务317264未替换，第一阶段入口保留。GPU0驻留655778／75789继续保留，目前无本任务模型推理。剩余退化案例助手审查、最终中文报告、最终全套测试和交付审计；第二阶段尚未最终交付。

- **跨检查点比较已生成：** comparison.json绑定三检查点已审计raw／metrics／selection，覆盖预定17项比较及全体／旧／新、body/screen、左右类别、完整题对与组件成本。policy C0相对initial C0为141→145/200（+2pp，95%配对source bootstrap区间[-3,7]pp），相对control C0为142→145（+1.5pp，[-3,6]pp）；policy DYNAMIC相对control DYNAMIC为130→142（+6pp，[1.5,11]pp），旧dev102→115，新dev28→27。policy DYNAMIC相对其校准选定FIXED为144→142（-1pp，[-6.5,4.5]pp），且policy在校准和dev均零工具调用，不能将收益归为工具使用。该比较使用已独立审计的严格答案；bootstrap区间为报告器计算，不宣称另有独立重算。剩余三条预声明真实运行、案例核查、在线发布、中文报告与最终测试，第二阶段未完成。

- **control dev完整验收通过：** run 20261015T104634Z_pengxingchen-91_trajectory_eval_control_dev_ccd328f6，实际源码99a5aa2及完整快照，主机pengxingchen-91；Python720067退出、会话22349 exit0，800条完整历史／图像／raw／调度成本核验和独立评分复算通过，见results_control_dev/verification.json、audit.json。C0/ST/FIXED/DYNAMIC各200题正确142/141/134/130，100题对52/52/48/48，格式失败0/0/22/1；旧160题正确115/112/107/102、80题对44/42/37/38；新40题正确27/29/27/28、20题对8/10/11/10。动态5次调用／13底层调用，均在旧dev；固定组各200次／546底层调用。全dev body正确65/65/62/50，screen77/76/72/80；body左召回.634615/.653846/.576923/.384615，右.666667/.645833/.666667/.625。组件时间145.6704/3433.1230/3605.1323/255.3512秒，历史工具重放非在线延迟。全部三检查点校准／dev均完成并独立验收，跨检查点比较已完成（会话1869 exit0，comparison.json）；GPU0驻留655778／75789保留。剩余：比较核查、三条预声明policy/control真实功能检查、退化案例审查、两阶段在线发布及最终全套测试，第二阶段尚未完成。

- **control dev已启动：** 完整校准验收与ST冻结提交99a5aa2后，运行四组各200题（旧160／新40，共800回答），实际推理源码99a5aa2及run/source_snapshot；run 20261015T104634Z_pengxingchen-91_trajectory_eval_control_dev_ccd328f6，主机pengxingchen-91，Python720067／会话22349，命令与日志见control_dev_launch.json。启动前GPU0仅驻留520 MiB、UUID一致，655778／75789继续保留。当前启动／加载中，核对实际gpu.json与进程，不重复启动；完整exit0后trajectory_report dev --variant control及check_trajectory_results.py --variant control --split dev，然后trajectory_comparison跨检查点比较、三条预声明policy/control实际功能检查、退化案例核查、两阶段在线发布与最终全套测试。第二阶段仍未完成。

- **control校准完整验收并冻结ST：** run 20261015T102517Z_pengxingchen-91_trajectory_eval_control_calibration_fb7e2670，实际源码7ef907a及完整快照；Python714999退出、会话56603 exit0，424条历史／图像／raw／调度成本核验及独立评分复算通过，见results_control_calibration/verification.json、audit.json。C0/ST/FIXED/DYNAMIC各106题正确78/71/55/70，53题对完整正确32/26/19/25，格式失败0/0/27/1；动态实际1次工具调用／3底层调用，其余105题未调用（其中1条动作格式失败）。body左召回.666667/.545455/.333333/.484848，右.65/.7/.5/.65；FIXED未通过ST锚点5pp门槛，selection_control.json冻结ST为唯一合格固定候选。live_control_cases.json在dev前按校准成功解析动作的首个sample_id预声明locate和answer功能样例，不按gold／正确性选择，格式失败另计、不修复。GPU0驻留655778／75789继续。下一动作：control四组dev各200题，报告与独立复算，然后跨检查点比较、三条已声明policy/control真实功能检查、退化案例审查、在线发布和最终全套测试；第二阶段未完成，不据结果调参。

- **control校准已启动：** policy dev完整验收提交7ef907a后，运行同预算追加SFT对照的四组各106题（424回答），实际推理源码7ef907a及run/source_snapshot；run 20261015T102517Z_pengxingchen-91_trajectory_eval_control_calibration_fb7e2670，主机pengxingchen-91，Python714999／会话56603，完整命令与日志见control_calibration_launch.json。启动前GPU0仅驻留520 MiB，UUID一致；655778／75789持续保留。当前启动／加载中，核对实际gpu.json与进程，不重复启动。完整exit0后trajectory_report calibration --variant control及check_trajectory_results.py --variant control --split calibration，再冻结选择并dev；随后跨检查点比较、预声明真实功能检查、案例核查、在线交付和最终全套测试。第二阶段未完成。

- **policy dev完整验收通过：** run 20261015T095022Z_pengxingchen-91_trajectory_eval_policy_dev_097690d2，实际源码c40890f及完整快照，主机pengxingchen-91；Python710591退出、会话74668 exit0，800回答完整历史／图像／raw／调度成本和独立评分复算通过，见results_policy_dev/verification.json、audit.json。C0/ST/FIXED/DYNAMIC各200题正确145/135/144/142，100题对完整正确54/47/52/54，格式失败均0；旧160题正确117/108/115/115、80题对45/39/42/45；新40题正确28/27/29/27、20题对9/8/10/9。动态全部200次直接回答、0工具调用；固定组各200次／546底层调用。body左召回.5/.557692/.519231/.403846，右.833333/.604167/.75/.8125；动态相对同模型C0的body左下降9.615pp，不能声称学到有效工具调用。全dev body正确66/58/63/60，screen79/77/81/82；记录组件时间162.8118/3552.1703/3493.3094/171.1031秒，历史工具重放非在线延迟。GPU0驻留655778／75789持续。下一动作：control校准四组各106题、报告与独立复算、冻结选择再dev；跨检查点比较、预声明真实功能检查、退化案例核查及两阶段在线交付仍未完成。不得据dev调参或重训。

- **policy dev已启动：** 完整校准验收与FIXED冻结提交c40890f后，运行四组各200题（旧160／新40，总800回答）；实际推理源码c40890f及run/source_snapshot，run 20261015T095022Z_pengxingchen-91_trajectory_eval_policy_dev_097690d2，主机pengxingchen-91，Python710591／会话74668，完整命令与日志见policy_dev_launch.json。启动前GPU0仅驻留520 MiB、UUID核对一致，655778／75789仍存活。当前启动中，核对实际gpu.json与同进程，不重复启动；完整exit0后trajectory_report dev --variant policy和check_trajectory_results.py --variant policy --split dev，再control校准／dev、跨检查点比较、预声明功能检查及在线交付。第二阶段仍未完成。

- **policy校准完整验收并冻结FIXED：** run 20261015T092950Z_pengxingchen-91_trajectory_eval_policy_calibration_70d69552，实际源码0ea6865及完整快照；Python704361退出、会话58882 exit0。424回答完整历史／图像／raw／调度成本核验及独立评分复算通过，见results_policy_calibration/verification.json、audit.json。C0/ST/FIXED/DYNAMIC各106题正确76/74/76/73，53题对完整正确30/28/29/28，格式失败均0；DYNAMIC全部106次直接回答，0工具调用，不能声称学到了有效调用策略。body left召回分别.484848/.606061/.575758/.424242，right .8/.65/.75/.8；FIXED通过ST锚点5pp门槛且题对优于ST，selection_policy.json按冻结规则选择FIXED（dev尚未运行）。live_policy_cases.json按已完成校准预测动作预声明首条answer功能样例，没有locate预测，明确缺失、不强制构造。GPU0驻留655778／75789继续。下一动作：policy四组dev各200题，报告与独立复算；随后control校准与dev、跨检查点比较、真实功能检查及两阶段在线交付。当前仍未完成第二阶段，不按校准结果重调训练。

- **远程同步已恢复：** control正式训练验收0ea6865、policy校准启动c76db96及历史超时记录4507edd均已推送，origin/main已实际核实为4507edd0c22fbba2fca78b6dd85fec31b1c1dfb3。先前两次超时不代表产物丢失。policy校准704361／58882仍在原run执行，已完成C0并进入ST；GPU0驻留655778持续存活。继续完整校准、独立验收、冻结选择及dev，不重跑训练。

- **policy校准评测已启动：** 两组正式训练独立验收提交0ea6865后，按冻结协议启动全部四组各106题（424回答）；实际推理源码0ea6865及run/source_snapshot，run 20261015T092950Z_pengxingchen-91_trajectory_eval_policy_calibration_70d69552，主机pengxingchen-91，Python704361／会话58882，命令与日志见policy_calibration_launch.json。GPU0启动前仅驻留520 MiB，655778／75789保留，须核对实际gpu.json。当前启动中，不重复启动或使用部分结果；完整exit0后运行trajectory_report calibration --variant policy、check_trajectory_results.py --variant policy --split calibration，再冻结选择并执行dev；control校准／dev、跨检查点比较及在线交付仍待完成。

- **正式control训练完成并独立验收：** run 20261015T084452Z_pengxingchen-91_trajectory_sft_control_2cf35f6e，实际源码17a6d3d及run/source_snapshot，主机pengxingchen-91；Python691656已退出，会话83555 exit0。1280微批次／160更新，57462监督tokens、603218输入tokens、227800视觉tokens，训练记录2599.6974秒；实际参数L1变化1654.5160241127014，适配器SHA 0dc8bcedf65a4e17cf2f0b6fe9a42a740911a3888054c817c997be80424d13d4。check_trajectory_training.py --variant control exit0，监督／顺序／token边界／成本／实际权重与源码核验通过，紧凑记录training_control/，完整权重NAS run/adapter。两组正式训练均完成，但新检查点评价尚未执行、不能推断增益。GPU0驻留655778／75789持续存活，按用户要求作业结束后保留。下一步policy校准完整424条→报告与独立复算→冻结固定选择→dev；随后control同流程、跨检查点比较及在线交付，第二阶段未完成。

- **正式control训练已启动：** policy完整验收提交17a6d3d后，从相同原始adapter启动control，实际源码17a6d3d及run/source_snapshot；run 20261015T084452Z_pengxingchen-91_trajectory_sft_control_2cf35f6e，主机pengxingchen-91，Python691656／会话83555，命令／日志见control_train_launch.json。启动前GPU0仅驻留520 MiB、UUID核对一致，655778／75789驻留继续。当前启动中，不重复启动；待1280微批次／160更新完整结束并exit0，运行check_trajectory_training.py --variant control。之后policy/control各自calibration→报告及独立复算→冻结固定选择→dev→报告及独立复算，再跨检查点比较和在线交付。第二阶段尚未完成。

- **正式policy训练完成并通过独立核验：** run 20261015T075344Z_pengxingchen-91_trajectory_sft_policy_c8d8f9ed，实际源码e923144及完整快照，Python676335退出、会话17285 exit0。1280微批次／160更新，59797监督tokens、799259输入tokens、312142视觉tokens，训练记录时间2986.7256秒；实际参数L1变化1552.760778427124，适配器SHA b4c54be1c5975a6d13ba0518ea7f0a327fa203c1b13a4976f700e7d0c66c01b9。完整监督／顺序／token边界／损失／权重与源码独立核验通过，紧凑记录training_policy/，完整权重在run/adapter（NAS，不入Git）。GPU0驻留655778／75789继续。下一步control正式160步训练并核验，再分别校准固定选择、dev评价、比较及在线交付；训练成功不代表准确率提升，评价尚未执行。

- **正式policy训练已启动：** 实际源码e923144及run/source_snapshot；run 20261015T075344Z_pengxingchen-91_trajectory_sft_policy_c8d8f9ed，主机pengxingchen-91，Python676335／会话17285，命令与日志见policy_train_launch.json。两组smoke已独立验收，从原始adapter开始正式1280回合／160步训练，不使用smoke权重。GPU0启动前仅驻留520 MiB、UUID核对一致，655778驻留继续。当前启动中，不重复启动；检查实际gpu.json、status与同进程，完整结束后运行check_trajectory_training.py --variant policy，再进行control正式训练及两组校准／dev／在线交付。第二阶段尚未完成。

- **control冒烟训练独立核验完成：** run 20261015T075207Z_pengxingchen-91_trajectory_sft_control_smoke_e4f18b78，实际源码6ba7349及完整快照，主机pengxingchen-91，Python675398已退出、会话13171 exit0；GPU0 UUID不变、驻留655778继续。8 micro steps／1 optimizer step、313监督tokens，实际参数L1变化22.6948515586555；独立监督／token／权重／源码核验通过，见training_control_smoke/audit.json，启动身份control_smoke_launch.json。两组smoke均通过，下一步各从原始已验收adapter执行正式160步训练，再独立验收和校准／dev评价。前次远程同步已恢复并确认6ba7349，旧超时记录为历史状态。

- **policy冒烟训练及独立权重核验完成：** 同run 20261015T074844Z_pengxingchen-91_trajectory_sft_policy_smoke_9cda8282，会话34792 exit0；实际GPU UUID与预期GPU0一致，8 micro steps／1 optimizer step、328监督tokens，实际参数L1变化22.68607521057129，完整源码／监督／token边界／权重SHA核验通过，见training_policy_smoke/audit.json。GPU驻留继续保留。下一步control smoke及独立核验，然后policy/control分别从原始adapter正式训练。当前Git push两次30秒超时，远程SHA未确认，GitHub交接未完成；本地提交和NAS原始产物均保留。

- **policy冒烟训练已启动：** 全套129测试通过（12.862秒，prepared_tests.log）；准备完成提交5a083a0，实际训练源码同提交及run/source_snapshot。run 20261015T074844Z_pengxingchen-91_trajectory_sft_policy_smoke_9cda8282，主机pengxingchen-91，Python673942、会话34792；命令／日志／身份见policy_smoke_launch.json。启动前GPU0仅驻留520 MiB，UUID核对不变，655778驻留继续。当前启动中，须核查实际gpu.json与进程并等待终态；完成后执行check_trajectory_training.py --variant policy --smoke，随后control smoke及正式训练。不得将冒烟权重作为正式训练起点。

- **ST teacher完成、训练监督已冻结并通过独立核验：** run 20261015T065405Z_pengxingchen-91_trajectory_teacher_ST_226a95a4共640条、0格式失败，会话99948 exit0，Python657878已退出；raw SHA897606810a6cf7b1ccf1a74bbe95bc306b224c7389e75cd7f3756f40670a724b，实际源码e51b37e及完整快照／提示／图像核验通过。training_protocol.json在59a55b4源码下冻结；policy和control各1280监督回合、640道main train题，独立检查顺序／目标／train-only通过；policy决策45 locate／595 answer，机器辅助证据仍为false。GPU0驻留655778／75789继续存活。下一步policy/control smoke及独立权重更新核验，然后各自从原adapter正式训练；训练、后续校准／dev、在线交付均未完成。

- **ST主训练集回答采集已启动：** 完整工具验收提交e51b37e后，实际推理源码e51b37e6d086dba222b44ead8ef767b5c7b1d9b7及run/source_snapshot；run 20261015T065405Z_pengxingchen-91_trajectory_teacher_ST_226a95a4，主机pengxingchen-91，Python657878／Conda657869，会话99948，日志/tmp/spatialframe-trajectory-teacher-ST.log，命令／输入SHA／GPU见teacher_ST_launch.json。运行前核查GPU0并确认实际配置UUID仍GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2；驻留655778／会话75789继续共存，未主动释放。当前ST处于启动／加载，不能认定完成或重启。下一步待640回答完整结束后执行check_trajectory_teacher.py ST，随后trajectory_training prepare、policy/control训练前独立核验、smoke及正式训练；不使用部分ST回答，第二阶段仍未完成。

- **主训练集真实工具采集完整通过验收：** run 20261015T043401Z_pengxingchen-91_trajectory_tools_e8186fea的640条全部结束，Python615439退出、会话96483 exit0；464 ok／176 unavailable，1690次实际底层调用，总记录工具时间8237.0243秒。完整输入顺序／覆盖、失败原图回退、实际调用与观察一致性、所有原图／叠图／裁剪哈希及完整源码快照核验通过，紧凑原始记录与audit在tools_verified/。tools.jsonl SHA426573db043d831ac031993e9f958d22474632f17ea76ec1b18857506527dd2c；实际采集源码6779c0a及run/source_snapshot。全部失败记录保留，不把自动几何验证标为人工证据。下一步同GPU0运行完整640题ST teacher并独立核验，再冻结训练监督与执行policy/control smoke和正式训练；GPU驻留当前655778／会话75789，训练尚未开始。

- **GPU驻留身份更新（2026-10-15 06:46 UTC）：** 第二次驻留646648／会话62454再次实际终止、退出137，当前cgroup oom与oom_kill均0，内核日志无权限读取，原因仍未知。原记录保留gpu_hold_20261015T061336Z_terminated.json；同卡确认空闲后新驻留PID655778／会话75789，主机pengxingchen-91、UUID不变，nvidia-smi PID545299／512 MiB。以gpu_hold.json和新launch为当前身份，不能按旧status判断存活；长作业期间同时核对驻留会话。CPU采集615439同run持续运行，最近613/640（443 ok／170 unavailable）；尚未训练。

- **GPU驻留异常退出后已恢复（2026-10-15 06:13 UTC）：** 原驻留635485／会话22584实际消失，终止退出码137；旧status仍为holding，不能据此判断存活，原因未知，不推断OOM或他人操作。确认同GPU0空闲后按用户保留显卡要求启动新驻留，主机pengxingchen-91、PID646648、会话62454，nvidia-smi命名空间显示480722／512 MiB；UUID仍GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2。当前身份以gpu_hold.json为准，旧身份保存在gpu_hold_20261015T053828Z_terminated.json，启动记录gpu_hold_restart_launch.json，旧运行目录未改。CPU工具615439仍为原run，最新463/640（337 ok／126 unavailable），继续等待完整输出；无新训练，后续验收与训练顺序不变。

- **跨检查点比较已实现、待真实训练结果：** trajectory_comparison只接受initial/policy/control三组审计绑定的完整dev与校准固定选择，输出三检查点同条件，以及policy动态对control原图／固定／动态的逐题、配对、body/screen、左右类别转移及模型／工具成本；全部比较预先列举，不按dev挑胜者，不修改冻结训练／推理代码。3项计数／完整配对／原始答案保护测试通过；全套结果见comparison_tests.log。当前无真实comparison.json，必须待两个新adapter的校准／dev完成后执行 `python -m mirrorframe.trajectory_comparison` 并纳入最终核验报告。CPU同run615439仍活跃，最近349/640（244 ok／105 unavailable）；GPU驻留635485未释放。下一步仍为完整工具验收→ST teacher→训练与评价，不重启采集或以部分数据训练。

- **训练工具验收入口已补齐：** scripts/check_trajectory_tools.py在完整640条后核对实际顺序／覆盖、原图和两种渲染哈希、失败原图回退、调用顺序与计数／时间、观察和真实记录一致性、框点几何及完整源码快照，输出tools_verified紧凑包，不把自动几何认定成人工证据。5项篡改／错误处理测试通过，全套126项通过（tool_audit_tests.log，11.079秒）。已对采集中的331条完整记录做只读前缀核验并通过，未产生全量通过声明；当前同主机同PID615439仍采集，最近333/640（237 ok／96 unavailable），无重启。GPU驻留635485仍保持，原冻结运行代码未改。下一动作在该run完整结束后执行 `conda run -n spatialframe python scripts/check_trajectory_tools.py`，然后确认同GPU0并启动ST teacher；后续训练／评价顺序不变，阶段未完成。

- **initial dev核验与真实按需集成已完成（2026-10-15 05:42 UTC）：** 800条raw及完整源码／历史／图像／调用成本核验通过，独立计数见results_initial_dev/audit.json。C0/ST/FIXED/DYNAMIC各200题，正确141/136/115/138，完整正确题对53/49/35/49；FIXED格式失败30，其余0，DYNAMIC实际调度6次／18底层调用。旧160题分别113/105/89/112正确，新40题28/31/26/26；body左右召回及转移见metrics.json，不据dev改已冻结方案。预声明的两条initial live检查在同GPU0以新进程完成（源码2247c7382f70ef70cef19635e9d9deaab5308215），locate真实执行3次底层调用，answer零调用；两例全部raw文本与重放一致，locate观察／置信度／调用结果（除计时）／两种渲染哈希一致。证据live_initial_verification.json及live_initial_{locate,answer}/；两次run/source_snapshot在NAS，命令与路径见对应launch.json。仅证明这两条功能与复现检查，不增加dev分数或人工证据。当前无模型推理进程；GPU驻留635485继续，CPU工具615439同run仍运行，最近319/640（227 ok／92 unavailable）。下一动作：完整640工具结束后核验并启动ST teacher，再prepare训练集、独立训练前检查、policy/control smoke与正式训练；各检查点校准选择后dev核验，最终统一在线交付。第二阶段尚未完成，不能将initial结果当作新策略结果。

- **用户要求保留 GPU（2026-10-15）：** initial dev 已完成800条，完整结果核验待执行；GPU0（UUID GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2）现由轻量驻留进程持续保留，主机pengxingchen-91、本命名空间PID635485、会话22584，nvidia-smi显示PID401600／512 MiB；不执行空算，也不是系统独占锁。身份、源码SHA与命令见artifacts/trajectory_sft_v1/gpu_hold.json，脚本与实时状态在artifacts/runs/20261015_gpu0_hold_pengxingchen-91/。后续作业先核对UUID并继续同卡；驻留低于冻结选择器1000 MiB阈值，可保持驻留与模型共存，不必先释放。不要仅按历史PID停止进程。用户明确授权该驻留例外，跨主机接管须确认现有持卡进程。CPU工具同run仍运行，最近300/640（214 ok／86 unavailable）；未暂停训练计划，训练尚未开始。下一步仍为initial dev报告／独立核验、预定真实按需检查，之后等待完整工具数据再执行ST teacher及训练。

- **无缓存的按需运行接口已实现：** trajectory_live只接受当前图像／问题与检查点，不读取gold、历史评价图像或工具缓存；模型先决策，locate时才校验并初始化实际DINO/RTMW，返回真实工具记录与叠图。直接回答不初始化工具，初始化失败显式unavailable／空观察，最多一次调用。保存实际墙钟、模型／工具加载和底层计算时间，功能检查不作为额外dev分数或延迟基准。运行元数据／权重检查通过，全套121测试通过（live_implementation_tests.log，11.067秒）；真实按需运行尚未执行。live_initial_cases.json预先固定initial校准中按sample_id首个locate和首个answer样本，仅按预测动作选择，不读gold或dev结果；待initial dev结束后依次新进程运行这两个无评分检查，核对实际触发与原缓存观察／回答一致性，不强制动作或修复输出。当前initial dev仍同run626793、CPU工具仍同run615439；尚无新策略训练权重。

- **训练验收脚本与真实token边界检查完成：** check_trajectory_training可在训练前独立重建640题的动作／状态目标、固定顺序与来源，在smoke／正式训练后核对全部步骤、监督token、有限loss、实际adapter张量更新和源码快照；只保存紧凑日志，权重仍NAS。真实processor五种对话／目标的逐token边界核查通过（mask_full_target_check.json；早期三种结果mask_token_check.json保留），全套118测试通过（training_audit_tests.log，11.333秒）。此为验收工具验证，尚无新训练权重。initial_calibration_format_review.json保存文本核查：FIXED26格式失败中20顶层schema／4状态schema／2JSON语法，不修复输出，不作解剖或几何正确性断言。当前initial dev同run626793仍运行（最近FIXED89/200），CPU工具同run615439为197/640（147 ok／50 unavailable）。下一动作不变，待现存作业完成后依次核验，不重跑或混用部分结果。

- **initial dev已启动：** initial校准审计与ST选择提交e1d641b后启动，实际推理源码e1d641b及run/source_snapshot，run `artifacts/runs/20261015T050745Z_pengxingchen-91_trajectory_eval_initial_dev_eb014bcc`；主机pengxingchen-91，Python626793／Conda626674，会话99655，日志/tmp/spatialframe-trajectory-initial-dev.log，完整身份见initial_dev_launch.json。复用原200题C0/ST，新增200题FIXED与200题DYNAMIC，按冻结协议独立推理；不把当前初始化状态记成完成。CPU tools同run615439继续（最近155/640、112 ok／43 unavailable）；仅一个GPU任务。后续先完成initial dev核验，CPU工具完成后核验并运行ST train teacher，再冻结监督集与执行policy/control smoke及正式训练。

- **initial校准完成并冻结ST，准备dev：** run 20261015T045204Z_pengxingchen-91_trajectory_eval_initial_calibration_5fcbab1a已exit0、Python622105退出；424条（原C0/ST各106条完整复用，FIXED/DYNAMIC各106条新推理）。逐条历史／图像／raw／调度成本及全源码快照核验通过，独立计数一致，见results_initial_calibration/verification.json、audit.json。C0/ST/FIXED/DYNAMIC分别75/76/54/69题正确，29/29/16/27对，格式失败0/0/26/1；DYNAMIC调用4次定位器／11次底层工具。body左召回.6061/.6970/.3939/.4848，右.6/.6/.5/.6，FIXED未过ST锚点5pp门槛，唯一合格固定候选为ST；selection_initial.json于2026-10-15T05:06:32Z冻结，未据结果改提示／评分／训练方案。工具CPU采集仍存活，训练尚未开始。

- **在线交付生成器已就绪、尚未发布：** publish_trajectory_review须三检查点dev独立核验全部完成后才生成200题页，链接第一阶段与前序SFT；图片懒加载，2400份原始详情仅展开时请求，支持检查点、类别、变化与调用筛选。check_trajectory_review检查所有图像、筛选、按需加载和链接；两入口--help通过，全套115测试通过（review_implementation_tests.log，11.283秒）。实际页面与浏览器验收仍待真实dev齐全，不把代码验收当作结果交付。

- **第二阶段结果报告与独立复算已实现：** trajectory_report仅接受完整run，逐条重建实际对话／图像哈希，核对动作触发、工具失败、所有回合token与时间；按body/screen、左右类别、配对、纠错／致错和source_group bootstrap生成报告，原始raw不修复。独立check_trajectory_results使用单独JSON解析与整数／类别／配对转移／成本计算，拒绝改写答案及伪造调用；明确不独立复算CI。全套115项测试通过（report_implementation_tests.log，11.674秒），含完整合成报告与独立复算联测和篡改拒绝。此为报告软件验收，不冒充真实结果验收。校准仍为同run622105，最新FIXED 61/106；CPU工具同run615439最新114/640（84 ok／30 unavailable）。未改冻结推理／训练源码，未重启作业，训练尚未开始；完成后先report与独立audit，再select并进入initial dev。

- **训练前校准运行中：** C0 teacher结束后已启动initial校准，实际源码4c98352及完整run/source_snapshot，run `artifacts/runs/20261015T045204Z_pengxingchen-91_trajectory_eval_initial_calibration_5fcbab1a`，主机pengxingchen-91，Python622105／Conda622014，会话97761；命令、日志、源码完整SHA见initial_calibration_launch.json。仅占一张运行前确认空闲卡，C0/ST校准原始结果复用不重跑；新跑FIXED/DYNAMIC。CPU工具同run615439继续（最近86/640、68 ok／18 unavailable）；不可重启任何现存run。待校准完成后独立核验并冻结initial固定模式，再运行该检查点dev；ST teacher仍需完整640工具结果，训练尚未开始。

- **训练集C0完整采集及评价协议冻结：** C0 run 20261015T043948Z_pengxingchen-91_trajectory_teacher_C0_5e1f2e43已exit0、Python617925退出，640条／0格式失败；raw SHA 0a07d4b86e28a3a43f589215cfd13685b6b6808de5d48a2013b692564f042fc2。独立覆盖／原始解析／提示／图像及全源码快照核验通过，紧凑证据见teacher_C0/与teacher_C0_verification.json。CPU tools仍在同run采集，不重启。新增evaluation_protocol.json冻结initial／policy／control三检查点的C0/ST/FIXED/DYNAMIC四组；每个检查点只在53对备用train按配对、单题、宏召回、token、既定顺序选ST或FIXED，body每侧召回不得比ST低超过5pp，dev四组全部报告不回头选。initial C0/ST直接复用第一阶段同条件原始结果，FIXED/DYNAMIC新推理。冻结范围含训练实现，后续不据dev调训练方案；一次调用、最多两种图／三次图像编码、总256输出token，真实工具重放成本单列。全套111项测试通过（evaluation_implementation_tests.log，10.938秒）；训练前校准尚待启动，训练和动态dev仍未完成。

- **第二阶段训练与动态执行代码已实现、未训练：** trajectory_policy的DYNAMIC先看原图生成动作，只有locate才调用延迟工具提供器，最多一次；固定FIXED复用相同工具后对话，保留C0／ST，生成总上限256（决策最多32，余量留给最终回答），最多两种图像，各262144像素，重复处理的原图视觉tokens也计费。trajectory_training待完整tools及C0/ST后构建监督并冻结；policy与control均warm-start最终adapter，1280个assistant监督回合／160步、LR5e-5、相同优化器与图像上限；control为原图答案／状态追加SFT，只称优化步数匹配，实际token／耗时单报。smoke权重丢弃且不接续正式训练，检查参数确实更新。严格动作、延迟工具访问、失败成本、完整raw覆盖和篡改检查在全套108测试中通过（training_implementation_tests.log，10.893秒）；当前代码入口尚未实测GPU训练，不认定训练完成。当前C0采集425/640，工具57/640（45 ok／12 unavailable），继续同两个进程，无新增GPU作业。下一步实现并冻结校准／dev评价和选择协议，训练前后以及control都对照C0/ST/FIXED/DYNAMIC；选择只用53对备用train，全部实际资源上限和重放工具成本清楚标注，随后在线交付与独立核验。

- **训练集C0反事实采集已启动：** 主机pengxingchen-91，源码56819e8及run/source_snapshot，run `artifacts/runs/20261015T043948Z_pengxingchen-91_trajectory_teacher_C0_5e1f2e43`，Python617925／Conda617849，会话2933，日志/tmp/spatialframe-trajectory-teacher-C0.log；运行前GPU核查后仅使用GPU0（UUID GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2）。CPU工具run继续存活，已完成29/640题（23 ok／6 unavailable），详见各run/status.json；两个作业均无resume，不重复启动。此时teacher处于模型初始化，未声称已有完整C0结果。下一次续接先核查这两个实际进程与记录，再开发训练／对照入口；ST需要工具完整输出。

- **第二阶段轨迹接口与反事实协议已实现：** trajectory_dialogue提供严格动作解析、仅真实观察白名单、train-only动作teacher及多轮assistant-only loss；每题监督决策和工具后最终状态／答案两条，后者历史中的强制调用不计loss。工具可用且ST纠正C0错误才标locate，其余标接受的直接答案；这是机器辅助train动作，不是人工动作证据。真实processor三种对话掩码检查通过（mask_check.json），首次字符串消息兼容问题已修复；全套103测试通过（dialogue_tests.log）。teacher_protocol.json冻结640道main train的C0／ST回答采集，复用已保存adapter、同原输入提示和256输出上限；ST等待工具完整完成，C0可独立启动。尚未训练策略或进行新dev评价。

- **第二阶段真实工具采集运行中：** 冻结准备协议与无答案640题输入在artifacts/trajectory_sft_v1；启动源码6779c0a及run完整source_snapshot，run `artifacts/runs/20261015T043401Z_pengxingchen-91_trajectory_tools_e8186fea`。主机pengxingchen-91，Python615439／wrapper615431，命令 `conda run --no-capture-output -n spatialframe python -m mirrorframe.trajectory_tools run`，会话96483，日志/tmp/spatialframe-trajectory-tools.log；已核实进程存活且首条真实工具结果ok，CPU执行，无GPU等待。准备阶段全套100项测试通过（preparation_tests.log，11.692秒）；数据／图片／后端依赖和工具权重元数据核查通过。不可重复启动或把running当完成；下次先查本run进程和status。此准备协议不冻结尚未实现的训练／推理模块。下一步构造仅train的真实反事实动作标签、assistant-only多轮loss并warm-start已有adapter，再做同预算对照；训练及dev评价仍未执行。

- **2026-10-15恢复第二阶段：** 用户重新激活两阶段目标，同主机pengxingchen-91／同NAS，从干净main提交8727595接续，暂停交接已确认没有本任务计算或等待进程。现开发主训练集真实工具轨迹准备，640题仅图像和当前问题进入定位器；53对校准备用及所有dev不参与优化器或动作标签。第一阶段继续复用；第二阶段训练、动态策略及比较尚未完成。

- **2026-10-15用户主动暂停：** 暂停前阶段交付提交 `335c48c8d067ebe961469b572b3f677777e90e62`，分支main，主机pengxingchen-91，同NAS，接管时工作区干净。已在本机核查进程命令，无本任务训练、推理或等卡进程，无需终止计算；仅保留只读HTTP服务317263／317264供查看结果。第一阶段已完成，第二阶段未启动，无第二阶段部分输出；已有输入、模型、配置、run身份与校验记录见下列条目，不重复实验或重训。此次仅更新暂停交接文档并检查diff，无代码／数据变更；远端同步结果以本次回复为准。恢复时从下述“下一动作与验收”的真实工具轨迹SFT和动态策略继续，不自动开展GRPO。

- **2026-10-15第一阶段“类别退化与有限输入搜索”已完成，第二阶段尚未开始；用户随后要求暂停，当时暂停现已由上述续接解除。** 用户明确授权助手核查第一阶段后自动推进真实工具轨迹SFT与动态策略，最后统一人工检查；覆盖默认单阶段续接限制，不自动开启GRPO。当前main／pengxingchen-91／同NAS（//172.20.137.85/pengxingchen→/root/nas），本阶段实际推理源码与后续交付提交分开记录。
- **完整工具与校准：** 工具run `artifacts/runs/20261015T014002Z_pengxingchen-91_input_search_tools_88bcde1a`，实际源码b065333，306条（146条新调用＋160条复用），224 ok／82 unavailable；全覆盖和图像／来源哈希核验通过。校准run `artifacts/runs/20261015T021424Z_pengxingchen-91_input_search_calibration_7c65839b`，实际源码c0f3a9f，14组×106题＝1484条。使用未进优化器的53对train备用；原320 train与80 dev划分不改，最终SFT adapter复用不重训。冻结选择：审核CR、可部署ST、无工具C0；对应校准83／76／75题正确，33／29／29对。新提示多以left召回换取right召回，审核仅CR、部署C0／CT／ST通过5pp门槛。
- **dev完整评价与结果：** run `artifacts/runs/20261015T025246Z_pengxingchen-91_input_search_dev_4fa17936`，实际源码af7233f及完整source_snapshot，GPU0；冻结C0／CR／SR／CT／ST五组×200题＝1000条，全部严格格式通过。原80对正确数113／127／116／107／105，新增20对28／30／33／27／31；合并141／157／149／134／136，配对53／61／56／49／49。ST相对C0原dev−5pp、新增dev+7.5pp、合并−2.5pp（CI[−9.5,+4.5]pp），不能声称稳定自动增益。审核CR合并+8pp主要来自screen；原输入提示仍是最佳审核候选。完整结论见[第一阶段报告](input_search_v1_report.md)，不根据dev回头选提示。
- **退化及助手核查：** ST合并body总正确与C0同为62/100，但left多对3、right少对3，right召回−6.25pp；校准门槛不能保证dev不退化。工具可用不等于语义定位正确，实际查看了错误目标但答对、无工具观察却因状态提示答错等案例，见dev_visual_review.json。44道CT回退题与C0原始回答一致；ST回退题纠错5／致错4，可用题纠错15／致错21。未修正答案、标签或声称新增人工证据；evidence_verified=false，仍非独立final。
- **验收与在线页：** 输入／图像／工具来源、全源码快照、raw、独立整数／类别召回／配对／转移／成本、冻结选择复算通过；原dev C0／CR／CT共480条与上一轮逐字复现。全套97测试通过（tests_delivery.log）；Chromium检查200题、278张唯一图及筛选通过，截图已查看。在线 `http://127.0.0.1:8766/input-search/index.html`，沿用SSH 8766转发，按需加载图片；服务PID317264保留，客户端SSH端到端未重新验证。原SFT页面仍保留。
- **计算终态与保存：** 工具575601／575610、校准585580／585594、dev596449／596470均正常退出，工具／校准／dev会话29212／87658／24423均exit0；无本任务计算或等卡进程，GPU0释放后1MiB／0%。最终adapter权重SHA仍为下述77100593…，模型／完整runs／源码快照／PNG仅NAS；源码、紧凑raw／指标／哈希、HTML及截图随Git，资源清单见artifacts/input_search_v1/artifact_manifest.json。暂停run `20261014T155630Z_pengxingchen-91_input_search_tools_4f37ace1`及80条记录原样保留，未拼接；恢复前80条几何及图像逐项复现。远端最终SHA以交付消息为准。
- **下一动作与验收：** 按已授权第二阶段冻结main train真实工具轨迹与动态策略方案，以最终SFT adapter继续；动作标签仅来自train真实轨迹，保留机器辅助来源，用户／工具返回不计loss。53对校准备用不进优化器，dev不用于动作标签或超参。比较无工具、校准选定固定自动ST、同工具和预算上限动态策略；报告body/screen、左右召回、配对、纠错／致错、调用、token、耗时及失败。助手核查后交付两阶段在线入口，整体目标不能在此标完成。未来扩充仍每20条固定种子随机抽1条，发现错误扩大整组审核；不重做已完成标注。

- **2026-10-14辅助标签SFT固定输入对照已完成。** 同主机pengxingchen-91／同NAS，main；本轮接管5fc4395，训练／核验检查点04546d3、ff23e87、2061098均已推送。最终交付提交及远端SHA以交付消息为准。第4阶段中的辅助SFT子阶段完成，轨迹SFT、动态策略、GRPO及独立final尚未启动。
- **训练完成：** `artifacts/runs/20261014T143346Z_pengxingchen-91_assisted_sft_cbe09391`，160优化步、1280条任务（640答案＋640状态）、640道train题，监督token68342，训练2734.23秒（不含初始化），可训练参数3637248。实际源码基点5fc4395加protocol冻结模块哈希及run/source_snapshot；完整快照已核验。训练执行exit0，顺序／覆盖／有限loss／参数更新及权重哈希通过独立检查。
- **评价完成：** `artifacts/runs/20261014T152024Z_pengxingchen-91_assisted_sft_eval_9ac571b1`，实际评价源码ff23e87及run/source_snapshot，C0/CR/CT各160题，480条预测，exit0。旧80对基线原样复用，训练前后图像／提示SHA和实际输入／视觉token一致，不重复运行定位器，不改dev调参或挑checkpoint。原数据仍320 train／80 dev，evidence_verified=false。
- **结果：** C0/CR/CT正确数83/95/81→113/127/107（各160题），配对19/27/21→43/50/39（各80对）。body为37/37/36→49/52/47，screen为46/58/45→64/75/60。整体SFT有开发集收益，但不能单独归因于辅助状态；训练后CT仍比C0少对6题。body训练前几乎全答right，训练后两侧平均召回改善，同时right召回下降约21–24pp；该退化必须保留，不能概括为身体身份已解决。详见[最终报告](assisted_sft_v1_report.md)、results/metrics与analysis.json。
- **核验与资源：** 完整85项测试通过（tests_delivery.log）；独立raw整数／body-screen／配对／转移复算、全部训练记录、模型和源码身份、36回退题与C0逐字一致、160题480图及筛选验收通过。实际查看纠错、right退化及近似叠图输出不一致案例，没有新人工证据或标签改动。原训练wrapper534129／Python534155、评价wrapper547442／Python547456均已退出；GPU3（GPU-4f0efbd8-2ae8-d283-ad54-0f4f36e34004）最终1MiB／0%，无本任务计算或等卡进程，未停止他人任务。
- **在线只读页：** 沿用SSH转发8766，打开 `http://127.0.0.1:8766/sft/index.html`，按需加载图片。服务PID317264，根目录/tmp/spatialframe-online-review；8765回环服务PID317263保留。页面由scripts/publish_assisted_sft_review.py重建，浏览器验收不代替客户端SSH端到端验证，容器172.18.1.106不能作为直连入口。
- **保存与迁移：** 最终adapter在上述训练run的adapter/，权重SHA `77100593af2ebf0e2622962c68d3183d4cc8a6d19663eb33e3e5b8cb81afdf8f`，全部文件SHA见artifacts/assisted_sft_v1/training/training.json。adapter、完整runs／源码快照、原始提交、模型／环境和PNG仅NAS；源码、紧凑训练与评价raw、指标、HTML、检查和哈希清单随Git。Git不备份adapter；迁移缺失该checkpoint会阻塞依赖任务，不能默默重训。本训练入口不支持无损resume；失败预处理和smoke均保留。当前终态与完整身份以completion.json和artifact_manifest.json为准。
- **下一动作与验收：** 按[实施计划](implementation_plan.md)在train检查right类退化和任务／视图混合影响，再冻结真实工具轨迹SFT及动态策略开发；维持同后端、同预算固定流程和无工具对照，报告每类召回、body/screen、配对、调用和成本，不在当前dev反复调参。9B可选项仍暂缓。既有后续扩充每20条随机1条、错误扩大整组审核规则保持，不重做已审核批次。

- **2026-10-13 Word汇报交付（文档转换）：** main基点97e7924f1025cd0b9bd7f4152a77f438e91882a7，同主机pengxingchen-91／同NAS接续文档任务，初始工作区干净，fetch成功。新增[Word汇报](../reports/导师汇报_20261014.docx)，原Markdown不变；使用/tmp隔离安装的Pandoc与python-docx转换并设置A4、中文字体、表格宽度和分页。7图直接嵌入且与来源SHA一致，5表、11个固定源码版本的GitHub证据链接、章节及关键数字、DOCX ZIP结构检查通过；未安装Word／LibreOffice，未作实际页面渲染验收。输入／输出SHA、生成器版本及检查记录见reports/assets/20261014/word_export.json；本次只改文档索引／进度并新增DOCX与导出记录，无实验、训练、GPU等待或资源阻塞。下一实验仍为第4阶段辅助状态SFT，远端SHA核验以交付消息为准。
- **2026-10-13汇报配图修订（仅文档与图片副本）：** main基点9cd34da37562b52e69ff6f911495d552eb16e94c，同主机／NAS，接续上次文档交付，初始工作区干净，fetch成功。按用户要求将导师汇报改为口语化表述，补齐六组提示对照、完整六组结果表及7张实际实验输入图；图片无改绘，来源与逐图SHA见reports/assets/20261014/manifest.json。图片逐张目视检查，并检查解码、来源哈希、相对链接、结果表及git diff；未运行模型、训练或等卡，无新增run和资源依赖。改动范围仅汇报、配图清单／副本、索引与本进度；提交推送及远端核验以交付消息为准，下一实验仍为第4阶段辅助状态SFT。
- **2026-10-13汇报文档交付（仅文档）：** 同主机pengxingchen-91、同NAS，main基点8974ef05316762d3fc70acd9fb66fe01fec112a5，接管时工作区干净，原任务已有完成交接，本机未发现相关训练／推理／等卡进程，fetch成功。新增[2026-10-14导师汇报](../reports/导师汇报_20261014.md)，基于下述已完成实验及case_audit／results_verification整理；同步文件索引，检查文档链接、结果计数和git diff。不启动实验、不改数据／模型／配置，无新增run或中断工作；本轮仅提交这三份文档，远端SHA核验以交付消息为准。第3阶段完成状态及下一步第4阶段辅助状态SFT保持不变；当前材料无新增资源依赖，9B既有缺项仍暂缓。
- **2026-10-06第3阶段完成：400对开发数据及扩充评价已交付。** 分支main，同主机pengxingchen-91、同NAS（//172.20.137.85/pengxingchen→/root/nas）；接管干净源码3ab03b5ebcb0601b2575f54912da2beb4f82ae11，fetch确认同步后执行。实际推理源码为该提交及run/source_snapshot，后续交接提交不是推理源码。
- 用户440条逐条审核已接收，381对有效新增，主集保留旧92对并按冻结rank补入308对，最终320 train／80 dev、400对800题；73对有效备用。主集SHA256 `00b67588f18bdf7dcb98f6c88637ee958dfa141b28603044283371fdeb318397`，提交原件SHA `3fdd59af715cd2691d196c85620791de769cfa556fc03cb25a215ffdc103a564`。清单见data/annotations/assisted_reviewed_v3，仍evidence_verified=false。
- **完整run：** `artifacts/runs/20261006T054933Z_pengxingchen-91_expansion_eval_2372bec0`，100条工具、24条smoke、576条新增dev回答，exit0；旧32对经过哈希和实验条件检查后复用。冻结协议SHA `36d7a1fabb5f9c348529583c62d9d6a9dccb2304f9d23b15152f1bf215ebd34e`，run配置SHA `62b7da468006ab3c387853b3ff5977b698bd4f1207042140dd19b4edb4a5fe72`。Qwen3.5-4B及DINO/RTMW身份沿用协议与results/run_index，不重复下载。工具观察、状态及图像SHA与旧CPU尝试一致，见tool_repeatability.json。
- **结果：** 合并160题A/V0/VD/C0/CR/CT分别88/74/88/83/95/81题正确。公平对照V0→VD净+8.75pp、C0→CR净+7.50pp，收益集中screen，body净收益0；C0→CT净−1.25pp，区间跨0，仍无总体增益。新增96题分别52/40/49/46/55/47；不根据当前dev改提示或重跑追分。详见[中文报告](expansion_v1_report.md)及artifacts/expansion_eval_v1/results。
- **资源终态与检查：** wrapper316256／Python316279已结束，无本任务推理或等卡进程；GPU3（GPU-4f0efbd8-2ae8-d283-ad54-0f4f36e34004）结束时释放后1MiB／0%；最终复查该卡已再次被占用，本任务进程仍已退出，未停止他人进程。Conda spatialframe，冻结输入／环境verify、报告生成、独立results复算、浏览器96题288图及筛选通过；全套77测试通过（tests_delivery.log）。两例助手视觉诊断不构成新人工证据。
- **在线只读核验：** 沿用SSH转发8766，访问 `http://127.0.0.1:8766/results/index.html`，按需加载图片。服务PID317264绑定0.0.0.0:8766、根目录/tmp/spatialframe-online-review；仓库回环8765服务PID317263。下次先核实服务身份，不凭旧PID操作；临时结果页由scripts/publish_expansion_review.py重建，发布及浏览器记录随Git。容器172.18.1.106不能直接作为客户端入口。
- **保存范围：** 源码、数据manifest、紧凑raw、工具输出、metrics、核验页HTML及校验记录随Git；原始提交、完整runs/source_snapshot、模型/环境、PNG在NAS，图片可按原图和紧凑记录重建，Git推送不备份大文件。原失败run `20261005T154552Z_pengxingchen-91_expansion_eval_442bd476` 完整保留；根目录旧tool_records、run_config/status、execution.log、resource_handoff只代表前次GPU超时，当前完成证据以execution、completion和results/run_index为准。当前任务改动提交后远端核验以交付消息为准。
- **下一阶段：** 按[实施计划](implementation_plan.md)第4阶段实现辅助标签SFT分支，保留正式证据trainer门槛和evidence_verified=false；仅用train训练，冻结同预算原图／审核VD／自动工具对照，验收body、screen、配对及成本。9B容量对照因既有下载失败暂缓，不阻塞SFT；本轮未训练或运行final。未来扩充每20条固定种子随机抽1条、尾组也抽，发现标签／有效性错误扩大至该组全检；本批原逐条审核来源不改。

以下为上一轮审核入口交付记录；当前状态以本页上方2026-10-06交接为准。

- **2026-10-05第3阶段：候选预标注与助手监督已完成，等待用户审核；扩充接受及评价尚未完成。** 同机pengxingchen-91、同NAS（//172.20.137.85/pengxingchen→/root/nas）、main接续来源909bc349b7ec22cebd9129e564ab27eba2232b96；保留中断留下的277–372号记录，本轮继续373–440并复核登记的特殊案例。`data/annotations/expansion_v1/visual_review.jsonl`现440条，195 left／197 right／48 unknown，22条目标框缺失；均为助手建议，新增人工接受仍0。固定360 train＋80 dev候选、备用队列及全部5470源图的既有SHA／尺寸／近重复检查复用，旧92对保留；有效320 train／80 dev的最终目标尚未达到。
- **人工审核入口已生成：** [仓库页面](../artifacts/annotation_expansion_v1/index.html)，HTTP `http://127.0.0.1:8765/artifacts/annotation_expansion_v1/index.html`。可直接下载到本地浏览器打开的自包含文件为 `/root/nas/temp/expansion_review_20261005/index.html`，原图已内嵌；与仓库页使用相同packet，建议固定一种入口，迁移时用导出／导入备份。先填写审核编号并载入，逐项核对目标／人物／侧别／关节及同目标问题对后确认；无法判断填写原因。最后导出JSONL交回。审核要求来自AGENTS既定“自动预标注→助手监督→用户审核”，不能把本轮机器记录直接接收入库。
- **在线访问故障修复（2026-10-05）：** 用户直连172.18.1.106:8766超时；服务本机返回200，已确认容器环境，该地址不能当作客户端可路由入口。专用只读审核服务改为 `python -m http.server 8766 --bind 0.0.0.0 --directory /tmp/spatialframe-online-review`（本机PID267130），仅提供审核HTML及440张图片链接，原8765服务保留。127.0.0.1:8766页面和图片均200，sshd允许TCP转发；客户端应通过现有SSH连接转发8766后访问本地地址，客户端端到端访问尚待用户验证。不声称已证实是防火墙阻断或VPN零流量。临时目录可从冻结packet用assisted_ui生成，并把图片相对路径改为images/文件名、链接对应原图重建；无标注改动，无推理或GPU占用。
- 审核包 `data/annotations/expansion_v1/packet.jsonl`：packet_id `expansion_v1_6adace67fc07_4017b069eca3`，SHA256 fd2879705136402407425f09c416ffbcd0ea6885f29c81207670d5353ad29e97；440条全部pending、human_review=null、pair_verified=false、evidence_verified=false。409条有双侧候选锚点，这不是正确率或人工通过数。全部原图／编号／框范围／姿态引用经编译检查；哈希和结构证据见 `artifacts/expansion_v1/visual_checkpoint_440.json`。
- 原始真实工具v3完整run `artifacts/runs/20261005T043043Z_pengxingchen-91_expansion_tools_v3`（源码e6dcaa331f59a4866bd8ad5bf1f4575b708429d2、预测SHA 13f895486443cc33ff9193e619b50988a635b889c8462896c28123b9916d1a77）保留不变，v1/v2同样保留。本轮10个明确ROI补充真实RTMW：`artifacts/runs/20261005T091138Z_pengxingchen-91_expansion_roi`，CPU4线程，无GPU，正常exit0。源码基点909bc34加run内source.py及script_sha256代表实际快照；补充后的440条完整预测只追加10个pose，已逐条验证旧字段未变。助手查看四张补充图板，仅采用25、376号，其他8例仍混合／缺点／错位不采用；15／373／376／377主体框扩展，64清点记录复核原设置正确，353清除混入搭档的上肢点。紧凑原始补充与派生预测／run身份见artifacts/expansion_v1/roi_*。
- 浏览器验证：仓库页440张原图全部解码，确认→重载→编辑撤销确认／历史、实际拖动框点、导出导入、篡改来源拒绝均通过，未写入任何人工提交。Chromium需已有依赖路径：`LD_LIBRARY_PATH=/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu conda run -n spatialframe python scripts/annotation/check_browser.py --page URL --out JSON`。自包含页结果见portable_browser_verification.json；最后源码修改后全套72项测试通过，见tests_review_ready.log。初次浏览器启动因未设置依赖路径失败，复用现存依赖后成功，未安装新包。生成自包含页调用 `mirrorframe.assisted_ui.build_ui(packet, IMAGES, out, embed_images=True)`；文件哈希及大小见portable_review.json，HTML可重建，不把大体积内嵌图片提交Git。
- **9B容量对照未运行：** 原下载wrapper239500／Python239513已不存在；日志显示HF Xet CDN请求网络失败，Conda返回失败。保留 `/root/nas/model/Qwen3.5-9B` 部分文件，锁定revision c202236235762e1c871ad0ccb60c8ee5ba337b9a；本轮未重复启动下载。此可选项不阻塞人工审核。无本任务GPU推理或GPU等待进程；ROI和测试已结束。原只读HTTP服务保留供用户使用，不占GPU。
- **下一动作及验收：** 收到本批JSONL后，用冻结packet校验保护字段、逐条人工确认快照及审核编号；保留提交原件／SHA，按固定selection/split及有效问题对条件导出，再与旧92对版本化合并并检查320/80及上下肢配额。不足时按固定备用队列补充审核，不能用候选数填充有效数。新增dev方法冻结后再评价，报告源图／问题对／题目数及不确定性；未进行训练或final。当前交接只到人工审核门槛，不将整个第3阶段标为完成。源码、紧凑记录、审核packet／仓库HTML随Git；权重、完整runs、图板与离线内嵌HTML仅NAS，后者均可由原图和紧凑记录重建。最终提交与origin SHA核验在交付消息给出。

- **2026-10-05：人工裁定接收及下一阶段真实自动工具固定流程已完成。** 用户001导出两例body均left→right、框点保持，接收为 `data/annotations/assisted_reviewed_v2`；原v1保留，追加裁定来源，仍evidence_verified=false。原始提交SHA `34dfcfb94d7740bb5d06b0e2b189f436f74a55c4cf164ec1b504721a025e9c07`，归档路径见v2 manifest，紧凑接受记录随Git。
- 旧11组仅重评分，无重新推理；184题输入无变化。v2的A36/64、VD39/64、C40/64，配对9/10/12，见 `artifacts/pose_rescore_v2`。标签修正分数变化不是模型学习收益。
- **当前结果：A/V0/VD/C0/CR/CT依次36/34/39/37/40/34题正确（各64题），配对9/7/10/9/12/10（各32对）。** 同提示自动CT低于原图C0和审核框点CR，本轮无总体增益；C0→CT纠错3、致错6。自动工具完整观察52/64，12题回退（歧义10、无检测2），可用率不能冒充定位准确率。screen审核／自动坐标计算器32/32、19/32，body不适用。详细[中文报告](fixed_tool_v1_report.md)、[只读核验页](../artifacts/fixed_tool_v1/results/review.html)。
- 分支main，接管源码 `69c181e11166ebbcb2cd9c7ea7e2892aac3faecf`；**实际推理源码 `20d5fc3bd4bf1f8ecb5e91b8663e34a1c4da3ae6`，不是后续报告交接提交。** 主机pengxingchen-91，共享NAS `//172.20.137.85/pengxingchen`→`/root/nas`。完整run `artifacts/runs/20261005T025553Z_pengxingchen-91_fixed_tool_ff2149cc`，含snapshot、68工具记录、24smoke及384dev。协议SHA `a607e8a80639febb810fa909cc7309e9667527b3b26b7635bc9bf304496d6a6e`；更多配置／产物哈希见artifact_manifest与run_index。
- 运行正常exit0；同主机wrapper215695、Python215725（10:55:51启动）已结束，不复用PID；GPU2已释放至1MiB／0%，无本任务推理或GPU等待残留。原有只读HTTP服务127.0.0.1:8765保留供核验（Python85695、wrapper85675），不占GPU。原始导出、完整run及PNG仅NAS／本机；源码、v2、紧凑raw、工具记录及报告随Git。
- 模型：Qwen3.5-4B沿用 `/root/nas/model/Qwen3.5-4B`，revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`；DINO tiny `/root/nas/model/grounding-dino-tiny-a2bb814d`，revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`；RTMW官方20231122 256×192 ONNX的URL、路径和SHA见protocol.pose_manifest。工具权重按固定来源可重下，完整原始run不能用新预测冒充恢复。
- 环境Conda spatialframe；rtmlib0.0.16、onnxruntime1.23.2、opencv三个发行包4.12.0.88，headless解决缺libGL。旧清单onnxruntime1.30.0当前索引不可用，已如实记录替代，不称逐字复现。pip check通过，协议冻结实际版本。工具CPU调用178次、898.42秒；CT工具＋回答小计968.04秒，不含初始化／渲染／排队。
- 验收：全套64项测试、冻结输入／源码／环境核验、紧凑raw哈希与独立计数、六个比较复算、Chromium64题192图及筛选通过。A/VD/CR完全复现历史原始回答，12道回退题与C0原始回答完全一致。抽查记录保留检测错误和正确坐标下模型读反案例；不对当前dev调参重跑。
- **下一动作：继续实施计划第3阶段扩充开发数据（320 train／80 dev有效源图目标）。** 保留现有92对及历史暴露；来源去重、辅助预标注、助手监督、用户审核，新增dev先冻结方法再评价。真实工具语义筛选改进另版本在train验证，不以反复修当前dev追分。更大同系列容量对照视单卡资源确定。本轮未训练、未扩标、未运行final。
- 本轮只提交任务文件，无已知无关修改。GitHub SSH DNS此前持续失败；当前本地提交／最终push及远端SHA核验结果以交付消息为准，网络恢复后若仍未同步需先补推main。NAS可见不等于GitHub备份完成。


以下历史日志中的章节编号、PID、绝对路径与“下一步”描述只代表当时状态；当前接管依据本摘要及新版指南，历史命令按对应实验报告查阅。

## 已完成与当前任务

- P0数据审计、模型推理和LoRA smoke完成；这些证明工程可运行，不证明方法有效。
- 120条机器辅助人工审核已接收，92对有效问题（60对train、32对dev）；来源见 `data/annotations/assisted_reviewed_v1/manifest.json`。不重做标注。
- 跨服务器规则、只读就绪检查、迁移指南已实现。新机默认Conda环境+自动下载Qwen3.5-4B，不再要求复制旧机模型。
- **上一阶段：32对dev的四组真实配对诊断已完成自动验收。** [中文报告](paired_diagnostic_v3_report.md)、[只读核验页](../artifacts/paired_diagnostic_v3/results/review.html)、[指标](../artifacts/paired_diagnostic_v3/results/metrics.json)。A/B/C/D单题正确率53.125%/45.3125%/48.4375%/48.4375%；无总体增益，不作独立final结论。
- 本阶段不训练、不扩标、不运行final。后续顺序见[实施计划](implementation_plan.md)。

- **此前已完成：九组提示／数值／真实框点叠图开发对照及最终分析。** 完整叠图VD为37/64（57.8125%），原基线A为34/64（53.125%）；同提示V0→VD纠错6、致错1，全部为screen，body逐题对错状态不变；格式敏感性检查显示1道body侧别内容退化。相对原基线配对正确仍9/32，区间不支持稳定优越性主张。[最终分析](overlay_diagnostic_v1_report.md)、[实际输入核验页](../artifacts/overlay_diagnostic_v1/results/review.html)、[指标](../artifacts/overlay_diagnostic_v1/results/metrics.json)。未训练、未扩标、未运行独立final。

- **历史暂停任务现已完成，以下为2026-10-04暂停快照。** 11组关键点／骨架／图像数值组合协议与输入检查完成，全套56项测试通过；GPU等待与CPU备用进程均已停止。CPU仅完成31条smoke，dev为0，尚无新组准确率结论。[暂停交接与续接步骤](pose_diagnostic_v1_report.md#暂停与跨服务器续接)、[机器可读交接及部分原始输出](../artifacts/pose_diagnostic_v1/pause_handoff.json)。Agent工具选择思路已记入[实施计划](implementation_plan.md)。未经用户后续继续指令不自动重启。

## 资源与未完成事项

本机主机pengxingchen-91：环境 `/opt/conda/envs/spatialframe`，模型 `/root/nas/model/Qwen3.5-4B`，父目录 `/root/nas/model` 可由加载命令解析。官方revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，下载完成且官方SHA256匹配。本次九组正式运行仅用GPU2（RTX3090），已结束并释放；CPU备用已按登记规则停止、保留部分smoke。环境和权重不入Git。其他服务器遵循迁移指南，不要求同路径。

原始审核备份和完整旧runs仍仅在旧机（Git忽略），未转移。当前92对开发诊断不依赖它们；完整原始提交复验或历史运行复查才需要恢复。重新下载模型记录实际commit，不冒充旧权重严格复现。

## 上轮变更与交接（历史）

源码基点 `4d59ed12cf3472836373aa45958bc8ee4d9c4ea1`，main分支。用户选择减少重复验证、归档历史保留证据。本轮新增Conda配置、模型下载与统一路径模块；首次下载锁定commit，失败状态保留，重复运行复用缓存。推理/训练/就绪检查路径统一为显式参数→环境变量→项目缓存，保留旧机显式路径兼容。

AGENTS现在按当前任务读取资料，按变化运行必要检查；当前开发不等待未来阶段要求。新增文件索引和文件头说明规范。历史进度与旧实施计划归档，旧汇报及图片移到 `docs/archive/reports/`，引用已调整；原数据、idea、审核文件、实验运行及页面入口不变。仅清理可再生Python字节码缓存。

官方元数据只读检查成功：`Qwen/Qwen3.5-4B` 当前返回revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`、14个文件。本轮未把该查询等同权重下载；运行下载脚本时才记录实际固定revision。详细验证及同步结果在本节追加。

下一服务器命令：按迁移指南创建Conda环境、安装依赖、`python scripts/download_model.py`、`python scripts/check_readiness.py`，然后实现当前诊断任务。遇网络/GPU问题，保存失败并继续独立CPU工作；不要重复进行已经完成的人工审核。

本轮验证结果：在旧机既有`.venv`执行 `python -m unittest discover -s tests -v`，30项全部通过；模型下载、就绪检查、infer、train的--help均可运行。Conda YAML静态解析通过，51个手写配置/代码/文档/测试文件在索引中有记录，本地Markdown链接检查通过，`git diff --check`通过。Conda环境尚未真实创建，完整模型尚未下载，这两项由新机按指南完成。提交前fetch后本地与origin/main领先/落后0/0。

只清理src/scripts/tests内可再生的__pycache__缓存；环境、原始数据、idea、审核记录和实验运行未清理。此次交付准备同步main；最终提交与远程状态以Git引用核验为准。

## 2026-10-04 本机自动执行记录

- 分支main，来源8f9f6d630fe70b6f75f315c771b8e77654076725，主机pengxingchen-91。工作区原先干净，fetch及fast-forward成功。历史49364be实现曾被回退；本轮审查复用代码并修复锚点选择读取配对审核文本的问题，注册paired_perception_v2。
- 使用用户指定prefix创建 `/opt/conda/envs/spatialframe`，未修改base或其他环境。安装torch 2.5.1+cu121及configs/environment-tested.txt的固定依赖、项目editable；pip check通过。完整版本见artifacts/paired_diagnostic_v2/environment.json。
- 首次下载因代理缺少socksio失败，补装httpx[socks]后重试官方Qwen/Qwen3.5-4B。当前下载进程锁定revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，保存于 `/root/nas/model/Qwen3.5-4B`。未换镜像、模型或revision；权重不入Git。下载完整性以目录中.spatialframe-download.json和实际文件为准，不以此日志认定完成。
- 本机启动命令：`SPATIALFRAME_MODEL_DIR=/root/nas/model conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python scripts/download_model.py --out /root/nas/model`。创建环境、安装及后续完整命令见迁移指南第6节。
- 数据首次校验：184题/92对、train120题/dev64题、92张原图均可读取；哈希12e2ca258b70a6ba7e69f3cdafaa393a943e82cab8d18d2404e60dc8afb42494与manifest一致，source_group跨split无交叉。仍不证明来源独立，evidence_verified=false。
- CPU实现：当前题独立白名单输入、匿名肩/髋锚点、严格JSON评分、完整配对、2000次source_group bootstrap、四组纠错/致错及成本、中文报告和带原图/辅助叠图/筛选的只读页面。v2协议在dev推理前冻结于artifacts/paired_diagnostic_v2/protocol.json。
- 相关测试：10项诊断测试及7项模型路径/下载测试通过；pip check通过。尚无本轮真实smoke或dev结果，不以合成测试输出充当实验。初检GPU2空闲，其他卡忙；实际运行前重新检查，最多占用一张空闲卡。
- 本机环境、模型及完整runs不随Git备份；旧私有审核提交和旧runs仍未转移。下一动作：等待现存下载完成，执行就绪检查和四组smoke，再执行四组dev，生成核验包并完成阶段验收。

实现检查点：`conda run --prefix /opt/conda/envs/spatialframe python -m unittest discover -s tests -v` 全部41项通过；`git diff --check`通过。此为CPU实现检查点，不是阶段完成。

浏览器验收准备：安装可选playwright 1.63.0和Chromium 153.0.8010.12。首轮浏览器下载超时，安装器重试成功。Chromium启动先后暴露缺少共享库，已将Ubuntu Noble所需deb解压至/root/.cache/spatialframe-browser-deps，仅给浏览器设置LD_LIBRARY_PATH；未安装系统包。旧apt更新版本URL返回404，改用明确基础发行版本下载成功。Chromium真实启动通过，pip check通过；版本、deb校验和见browser_environment.json。新增scripts/check_diagnostic_review.py，等待真实结果页面后检查32张图片解码、64题、筛选和叠图。

03:56 UTC续接状态：官方模型下载仍存活（本会话exec session 25001，实际下载PID 71360；这些句柄仅供定位，续接必须重新核实进程/文件状态），日志持续有成功传输，未终止，不重新启动下载。直连官方HTTPS测试ConnectError，保持当前可用代理。smoke/dev仍未开始，阶段未完成；后续先等待现存下载的完成/失败返回，再执行迁移指南第6节。

04:03 UTC下载传输调整：Xet日志连续数分钟降至个位数KB/s且部分文件不增长，官方HTTPS Range试读1MiB成功（206，2.6秒）。已对本任务PID71360发送TERM并确认退出143，缓存未删除；原会话25001已终止。随后执行 `HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 SPATIALFRAME_MODEL_DIR=/root/nas/model conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python scripts/download_model.py --out /root/nas/model`（本会话session28843），从同一固定revision和现有缓存改用官方HTTP续传，未换镜像/模型/版本。缓存文件重新增长。下载后必须将manifest中的SHA256与已获取的官方LFS摘要逐项比较，结果保存在download_transport.json；未比较通过前不加载模型。Xet自适应并发机制见[官方文档](https://huggingface.co/docs/hub/xet/using-xet-storage)。

处理器预检：在权重下载期间仅CPU加载已完成的配置/tokenizer，发现原环境清单缺少torchvision，已安装与torch 2.5.1+cu121匹配的torchvision 0.20.1+cu121；处理器加载及pip check通过。已补入configs/environment-tested.txt、model可选依赖及迁移命令；provenance补记torchvision等全部模型相关版本。用首个训练smoke成员构造A/B/C/D输入，四组pixel_values SHA256完全一致，CPU检查结果见processor_check.json；无模型答案、不计为真实smoke。

04:22 UTC模型下载完成：14文件齐全，两个权重及tokenizer.json的大小/SHA256均与官方revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a的LFS元数据一致。manifest/hash核验/readiness保存在paired_diagnostic_v2目录；父目录解析到/root/nas/model/Qwen3.5-4B。模型下载session28843已成功退出，无需重下或重复哈希。

04:23 UTC真实v2 smoke A完成4题，GPU2，torch慢速兼容后端正常（未装可选FLA/causal-conv1d）。全部输出为带Markdown代码围栏的JSON，被严格解析器判为格式失败；停止后续smoke与全部dev。完整记录artifacts/runs/20261004T042305Z_pengxingchen-91_smoke_A_779e9759，紧凑原始失败输出与配置在paired_diagnostic_v2/failed_smoke_index.json。已在任何dev推理之前注册v3，明确禁止围栏；不放宽评分、不改变预算、不覆盖v2。v3从头做四组smoke，之后才运行dev。

## 2026-10-04 阶段交付（最新）

- 推理源码基点b69f491，main；v3协议冻结后未根据dev结果修改提示或预算。四组smoke全部通过，共16题。v3 smoke A完成后组间GPU短时利用率采样未回落，调度器保守停止；重新核实空闲后仅继续B/C/D，未重复A、未中断任何推理记录、未停止他人进程。
- 实际完成四组dev各64题，共256条真实预测，0格式失败、0unknown、0推理失败；单题正确数34/29/31/31，配对两题均正确数9/6/7/7。A→D纠错5/致错8，净−4.6875pp，95%区间[−14.0625,+6.25]pp。保持机器辅助来源和evidence_verified=false，不作独立最终结论。
- 完整运行及原始日志在 `artifacts/runs/stage_20261004T043126Z_pengxingchen-91/` 的执行索引和所指8个run目录；v3 smoke A来自已完成的前一调度。正式紧凑执行索引 `artifacts/paired_diagnostic_v3/execution_index.json` 包含每条实际argv及GPU检查。完整源码快照在每个run的source_snapshot，调度器源码另存launcher_snapshot.py；完整runs未入Git。
- 报告命令实际调用 `mirrorframe.paired_report.build`，A/B/C/D目录为执行索引的runs.dev，输出 `artifacts/paired_diagnostic_v3/results/`；等价CLI及从紧凑预测独立复算的命令见中文报告。既有原始输出哈希不变，四组整数正确数、配对计数和所有2000次source_group bootstrap/转移指标复算一致，见results/verification.json。
- 交付完整测试命令 `conda run --prefix /opt/conda/envs/spatialframe python -m unittest discover -s tests -v`，41项全部通过，日志 `artifacts/paired_diagnostic_v3/tests.txt`。数据首次校验和模型SHA已经通过，输入未变化未重复读取全量权重。
- 浏览器验收命令见迁移指南第6节，results/browser_verification.json确认32张原图全部实际解码、64题、错误/改善/退化筛选及叠图通过，无pageerror，不修改标注。回环服务从仓库根目录运行 `conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python -m http.server 8765 --bind 127.0.0.1`（本会话session79692；下次先检查实际服务，不凭句柄假定存活）。访问地址和SSH转发命令见中文报告。
- 助手查看了婴儿遥控器、甜甜圈、麦克风、7号球员四个案例的原图，解释记录在中文报告；不是新的人类审核，不改标签。额外坐标算术审计显示D的14/32道screen题不符所给坐标关系，错误因果归因仍未确定。
- 下一动作：用户核验四个重点案例及完整页面，然后另行冻结真实定位器/明确坐标关系使用对照的后续协议；本轮不继续扩标、训练、GRPO或final。旧私有提交、旧完整runs仍未转移；当前模型、Conda、浏览器缓存及完整runs仅本机/挂载NAS存在，不因Git推送而备份。
- 本轮先后检查点e050654、5390089、9a3c51b、b69f491已推送；最终结果提交和远程同步以最终Git引用核验为准。

## 2026-10-04 叠图与提示对照执行中

- 起点main 8de9a2a，工作区原先干净，fetch确认与origin/main一致。新增overlay_diagnostic及5项输入／栅格测试均通过。
- 九组A/D复跑旧基线，V0/T为原图/数值＋清晰说明，R为数值＋画面比较规则，VB/VC/VD依次叠目标/主体/匿名点，H同时给完整叠图和数值。V0/VB/VC/VD提示逐字相同，T/H提示逐字相同。
- 冻结前无本轮dev推理；已生成34张来源图的102张确定性PNG，和原图共136张输入图，68题输入哈希通过。PNG在artifacts/tool_views/overlay_diagnostic_v1，Git忽略，可按冻结清单重建。
- 运行命令：`conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python -m mirrorframe.overlay_diagnostic run --wait-seconds 21600`。四卡均被占用，进程等待内存<1000MiB且利用率<10%的单卡；每30秒记录状态，不停止任何其他进程。实际run目录和状态见execution.json与其指向的status.json。尚未获得新实验结果。

- CPU预处理检查完成：四道smoke题九组的真实HF视觉张量表明叠图已进入视觉输入，视觉token数和尺寸保持一致。未运行模型预测。助手查看麦克风/7号运动员实际PNG，框点位置与配色正常；不新增标注证据。方法与命令见[叠图对照报告](overlay_diagnostic_v1_report.md)。
- 报告生成与逐项验证代码已实现，额外2项配对指标/错误输入拒绝测试通过。GPU等待进程仍活跃，尚无本轮真实smoke/dev输出；协议提交4f58659已推送。

- 完整单元测试48项通过（artifacts/overlay_diagnostic_v1/tests.txt），本次实现未再改源码则交付可复用该结果。文档本地链接检查通过。当前待GPU的run为artifacts/runs/20261004T055952Z_pengxingchen-91_overlay_6db2995d；06:09 UTC确认Python PID97891仍活跃，exec会话42927；续接必须再查实际状态，不凭历史PID判断。

- 06:14 UTC续接：确认GPU等待PID97891仍活跃，四卡显存均>21GiB。额外在CPU/bfloat16/4线程对首条训练smoke A做资源可行性检查：加载14.66秒、生成47.13秒、合法JSON，结果见cpu_feasibility.json；未读取dev结果、未改冻结GPU协议，也未将CPU输出混入正式对照。单样本速度粗估全套约8小时，继续现存GPU等待，不启动CPU全量替代。完整probe源码/日志保留在artifacts/runs/20261004T061200Z_pengxingchen-91_overlay_cpu_probe。

- 06:17 UTC为避免GPU无限排队，后续调整为独立CPU备用完整对照（前一条“不启动CPU替代”为先前决策）。cpu_protocol.json冻结8线程/bfloat16、相同九组与输入/解码预算；按整套完成先后而非准确率选择，绝不拼接后端结果。已启动CPU run artifacts/runs/20261004T061749Z_pengxingchen-91_overlay_cpu_aa08a085，PID104526、exec99421；第一条训练smoke合法JSON，31.17秒。GPU队列PID97891/exec42927继续等空闲卡；只在GPU整套完成后才可取消自己的CPU备用，保留部分记录。
- CPU启动时git基点1d43efe，新增CPU源码尚未提交但完整source_snapshot和冻结SHA已记录；后续以快照/哈希复现，不将该git基点误称完整推理源码。CPU成本记录peak_cpu_rss_bytes，peak_gpu_bytes=null；报告与验证器已区分后端。当前阶段仍未完成。

- 06:21 UTC最新：GPU2释放后，原等待进程97891自动取得该卡，九组训练smoke已全部通过，dev A已进行到28/64。GPU只占一张卡，CPU备用仍在独立smoke；等待整套GPU完成后按登记规则保留并终止自己的CPU备用。GPU加载时基点同为1d43efe，完整source_snapshot/协议哈希为实际代码依据。

## 2026-10-04 九组叠图对照交付（最新）

- GPU完整run：artifacts/runs/20261004T055952Z_pengxingchen-91_overlay_6db2995d，36条训练smoke和576条dev全部完成；dev共7条格式失败（V0:3、R:2、VC:1、VD:1），严格计错；unknown/推理失败均0。A/D共128条原始回答逐字复现v3。输入、模型元数据、依赖与冻结来源核验通过。
- 正确数A/D/V0/T/R/VB/VC/VD/H分别34/31/32/32/34/35/35/37/35。主要同提示V0→VD净+7.8125pp，95%区间[0,15.625]pp；相对原基线A→VD净+4.6875pp，区间[−6.25,17.1875]pp。VD画面题24/32，身体题13/32；与V0的身体32题对错状态相同，不能等同答案内容相同。VD再加数值H净少对2题。
- GPU整套先完成后，仅终止自己CPU备用PID104526，完整保留23条训练smoke、0条dev及中断状态；selection/cpu_partial_index记录选择规则和哈希，不混合后端。GPU和CPU推理进程均已退出，核验HTTP服务继续提供只读页面。
- 报告与复算命令实际完成，所有指标、13项比较、来源分组bootstrap和单题/配对整数计数一致；全部dev视觉token数一致，V0/VB/VC/VD及T/H输入token公平对照通过。最终结果见overlay_diagnostic_v1/results。
- Chromium成功解码128张实际输入图，64题和筛选通过。截图发现缺CJK字体，已只在用户字体目录添加官方Ubuntu文泉驿Micro Hei并核对SHA；保留此前检查/截图，复验平台字体实际使用及中文可读性。字体来源在browser_font_setup.json。
- 最后源码变更后全套50项测试通过；中文分析包含4个助手视觉核查案例，仍保持evidence_verified=false。仅紧凑产物入Git，102张派生PNG可按冻结SHA重建；模型、Conda、完整runs及浏览器缓存不随Git备份。
- 当前阶段分析已完成。下一步仅为用户阅读/核验结果；后续可另行登记画面坐标计算器与身体身份绑定对照，当前不自动追加新实验或训练。最终提交与远程同步以Git引用检查为准。

- 最终逐题审计纠正了早先“全部无格式失败／body答案未变”的过强表述：实际7条围栏格式失败已正确计入原主指标；原指标无需修改。新增不改raw、只去围栏的事后敏感性检查：4条内容正确、3条内容也错，VD内容正确38/64、V0为34/64；VD仍保留screen净+5题，body内容净少对1题。VD→H的body严格纠错是格式修复，非新增侧别判断收益。中文报告已明确分开主评分与敏感性结果。

## 2026-10-04 后续计划修订

- 用户接受现有收益作为继续推进的开发信号，并提出人工检查后再推进。本轮将VD确定为主要候选，明确其单题/screen最高、配对与A/VB并列。
- 计划顺序：当前结果人工核查→A/V0/审核VD/真实工具VD固定流程对照（坐标计算器单列）→320/80有效源图扩充及可选较大模型对照→辅助状态SFT→动态轨迹与条件性GRPO。评估样本增加与训练收益分开，较大模型按各自基线衡量VD增益。
- 本轮只有文档改动；冻结协议、评分、已完成预测及标签均保持原记录。按文档变更要求检查链接和diff，不重跑模型或单元测试。下一次实际实验须先收到用户人工检查结果；不增加其他审批要求。

## 2026-10-04 关键点／骨架实验执行记录

- 源码基点46d8657，main；用户要求继续完成输入组合对照，原审核数据与所有旧协议保留。新注册pose_diagnostic_v1，11组×4训练smoke和64 dev题，204张派生PNG、34张原图；图像相同尺寸，完整预处理检查通过。
- 五项姿态输入测试通过；随后全套55项通过。报告与CPU备用新增后全套56项通过（tests.log），不以工程测试当模型结果。
- GPU等待run：`artifacts/runs/20261004T124605Z_pengxingchen-91_pose_a78721da`；初检四卡均有他人显存占用，未占用或停止他人GPU进程。CPU备用：`artifacts/runs/20261004T125001Z_pengxingchen-91_pose_cpu_de9e211e`，16线程bfloat16、同冻结输入，登记于cpu_protocol.json。按先完成整套而非准确率选后端，部分记录保留且不混合。
- 用户Agent工具选择思路已记录在实施计划：先固定输入筛选，再真实工具封装／轨迹SFT／成本约束动态策略；本轮不训练、不扩标。当前下一动作：等待完整run，复算11组、分离匿名与审核身份、生成核验页和分析；运行未完整不得标阶段完成。

### 用户要求暂停（2026-10-04，历史状态，已于10-05完成）

- 用户明确要求避免持续等待的token开销，暂停实验并保留新服务器续接资料；任务未完成，不再等待GPU或继续CPU。
- 本任务GPU等待PID139177与CPU推理PID142903均按命令行核验身份后TERM退出143，确认进程消失；未动其他进程。两份execution与完整run状态均标记paused_by_user。
- CPU31条smoke：A/VD/C/P/S/F/G各4条，N为3条，GN/I/IN尚未运行；dev共0条。已生成的每条raw连同哈希保存在pause_handoff.json并随Git提交；完整run、权重、PNG仍仅本机，未冒充已推送备份。
- 实现检查点4053d623cedc29fa7bbd1b22b5e210ddbad43a05（main）已推送；本次暂停记录会另作后续提交。来源、协议SHA、路径、实际停止状态均在pause_handoff.json。未改变冻结协议或评分，未训练、未扩标。
- 后续只在用户要求继续时：先读本页与pose报告的跨服务器说明，恢复环境和固定模型；必要时新增迁移协议适配本地路径/manifest，保留v1；新run从44条smoke开始，再执行704条dev。不能从N第4题接着拼，也不能混合旧CPU和新GPU答案。

## 2026-10-04 跨服务器操作指南修订

- 用户已确认：通用续接指令完成一个阶段，旧阶段完成则推进下一已授权阶段；无NAS时保持普通Git同步，不引入Release/LFS。仅更新文档，原实验暂停继续生效。
- AGENTS写入单一写入方、NAS接管、GitHub资源分类、恢复边界、60秒等待和完成／暂停统一交接规则；指南保存两段长期可用提示词。README改为链接当前状态，避免再次执行已完成四组诊断；实施计划的旧章节引用改为报告链接，文件索引同步更新。
- 修正冻结实验runner的实际限制：prepare接受模型路径，run读取冻结路径与完整manifest；迁移仍需下一执行阶段做版本化适配，本轮没有实现或声称已支持路径覆盖／断点恢复。
- 检查仅涉及文档链接／锚点、shell语法、CLI帮助和相关源码、两种存储方式的完成／暂停场景及git diff；未安装依赖、下载权重、重跑实验或全套测试。验收通过：129个本地链接／锚点、7段bash命令语法，download_model／check_readiness／pose_diagnostic／overlay_diagnostic的--help与相关源码行为一致，git diff --check通过。四种场景走读：NAS完成→确认单一写入后推进下一已授权阶段；NAS暂停→保留共享改动与部分run后续接；GitHub完成→核对任务提交及必要资源后推进；GitHub暂停→恢复可重建资源，缺失不可重建断点则只阻塞依赖工作。本机未发现本任务姿态推理／等待进程；提交前fetch后领先／落后0/0。

## 2026-10-19 视觉辅助准备任务启动（新分支，尚未交付）

用户附件授权本轮扩标与1A真实闭环，不授权六组训练/全量评价/RL。独立checkout `/root/nas/spatialframe_tasks/visual-assistance-prep`，分支`research/visual-assistance-prep-20261019`，基线`901bb16ab01e908b9df365de28ea193fd5bcf9a5`已确认等于origin/main；主机pengxingchen-91，CIFS源保持不变，旧任务已完成，旧checkout只读。

首批冻结420候选，训练上下肢各160、val内部评价上下肢各50，seed20260920；沿用近重复隔离和已接收473源图排除，首批哈希/尺寸全部核验。抽检seed20261005，21组，实际人工0、新接收0、助手核查0。队列及输入身份在`data/annotations/visual_assistance_prep_v1/manifest.json`；不称已扩到640对。Conda spatialframe pip check通过，mirrorframe.__file__确认来自本checkout，环境未更改。

正在实现版本化密集观察与真实预标注；下一步完成整批实际工具运行、逐图助手核查与顺序替补、旧train小型模型闭环、页面/测试/报告。尚无新模型答案或训练，不标阶段完成。完整交付后才停止供用户检查。
