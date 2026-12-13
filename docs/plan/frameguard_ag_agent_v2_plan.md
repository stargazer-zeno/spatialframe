# FrameGuard-Agent (AG-Agent v2) 修缮与持续推进实验总计划（Codex 可执行版）

用途：定义针对首轮 `AG-Agent`（`P0`–`P6`）五大审稿风险点的系统修缮方案、完整方法框架（**FrameGuard-Agent**）、强化学习提分机制、分阶段实验协议（`R0`–`R6`）及“规划/独立验收（Antigravity）+ 编码/实验执行（服务器 Codex）”的可持续推进规范。  
使用方式：每次仅向服务器 `codex` 下发一个阶段任务；阶段完成后经独立审计（代码隔离、封存哈希 `seal.json`、独立复算 `independent_recount.json`、全量 `unittest`）通过后自动续接下一阶段。严禁修改历史冻结工作区与运行产物。  
主要输入与输出：输入 `/root/nas/spatialframe_tasks/ag-agent-paper-v1`（基点 `bb1e354f`）已核验的模型缓存、官方划分与封存前向资产；输出新隔离工作树 `/root/nas/spatialframe_tasks/ag-agent-v2`（分支 `research/ag-agent-v2-20261213`）各阶段代码、单测、封存预测、独立复算与顶会终版图表包 `reports/v2_paper_final_bundle/`。

---

## 0. 立项背景、已确认决策与需要解决的五大问题

### 0.1 已确认的顶层执行决策（2026-12-13）

1. **P5 独立盲测集去循环化（暂不引入人工裁决）**：
   - 针对原 `P5` 直接采用 `Gemini-3.8-Flash` 单模型伪标签导致与 `Gemini Direct` 基线及混合工具链发生同源循环偏差的问题，重构**完全剔除 `Gemini` 参与定标的跨家族严格共识集 `P5-CrossConsensus`（`GPT-4.1` 预标注 $\cap$ `Kimi-K2.5` 独立标注）**作为主非循环独立机器共识基准，并保留原 `P5-312` 全集作为敏感性对照。
   - 严格遵守 [AGENTS.md](../../AGENTS.md) 科研诚信红线：所有机器共识标签显式保留 `evidence_verified=false`、`human_review=null`，如实披露机器共识口径，绝不冒充人工真值。
2. **自动化阶段续接与职责隔离**：
   - **规划与验收方（Antigravity）**：只负责制定阶段任务书、调度服务器 `codex` CLI、并在每阶段结束后进行只读独立验收审计；不直接手写实验业务代码。
   - **实现与执行方（Server Codex）**：在隔离工作树内完成代码编写、单元测试、CPU/GPU 实验运行、独立复算脚本与 `docs/progress.md` / `docs/file_index.md` 更新提交。每阶段验收通过后**自动接入下一阶段**。
3. **纯本地工具栈开源权重策略**：
   - 允许下载**固定版本并锁定 SHA-256** 的轻量开源四足动物姿态权重（如 `MMPose / RTMLib` 生态下的 `RTMPose-Animal / AP-10K` ONNX 模型，存入 `/root/nas/model/` 并登记下载校验清单），结合受限 Logit 候选选择器，构建 100% 零商业 API 依赖的 `Pure-Local` 栈。

### 0.2 首轮路线（`P0`–`P6`）暴露的五大核心短板及根因定位

| 编号 | 审稿风险点 | 现有实测表现（`ag-agent-paper-v1`） | 代码级真实根因 | 本计划对应修复模块 |
|---|---|---|---|---|
| **G1** | VLM 未真正读取证据，依赖 Python 硬覆盖 | `R-Marked = 68.14%`（低于无工具 `SFT-Cyclic = 68.71%`），`Init` 靠 `+1+ptp` 跳至 `85.03%` | 上游 SFT 仅训过单张原图，从未训过几何证据读取；`Init` 用无限权重 `logits += 1 + ptp` 完全旁路了 VLM | **R3 抗噪双流证据条件 SFT** + **R4 软仲裁 RL** |
| **G2** | 同图双参考系（Body vs Screen）崩盘 | `P6a` 4B 画面题 `67.31% → 48.50%`，同图双对率 **-14.21 pp**（9B **-18.91 pp**） | `compatible()` 未解析题干参考系，把所有 `left/right` 肢体题无条件硬覆盖为身体解剖左右 | **R1 双参考系符号算子解耦（$\mathcal{G}_{\text{ego}} / \mathcal{G}_{\text{alloc}}$）** |
| **G3** | 工具故障注入零容错 | `P6b` 左右翻转从 `85.55%` 跌至 **`33.21%`**，错框跌至 **`43.47%`** | 硬规则 `1 + ptp` 盲信工具，即使多排列视觉置信度 `>0.99` 也无权否决低置信/冲突工具 | **R3 20% 故障增强训练** + **R4 反事实抗噪仲裁 RL** |
| **G4** | `Pure-Local` 假性失败，高度依赖云端 Gemini | `P1c` Dev `Pure-Local` 仅 **`63.85%`**；混合方案 92.7% 耗时（`25~37s/题`）花在等云端 API | `paper_p1_local_tools.py` 让零样本 4B 自由生成文本/JSON，导致 449 题中 280 题格式或选框无效，且缺本地动物姿态工具 | **R2 受限 Logit 选框（0 格式错误）+ 本地 `AP-10K` 四足姿态** |
| **G5** | 强化学习未能稳定超越基线与监督对照 | `interactive_grpo_v2` **`-6.44 pp`**；`P3a` 路由 RL 未超越单参数熵阈值 | 旧 GRPO 在 `marked` 态未给 VLM 传符号证据、单序训练漂移且破坏高把握几何题；旧回退 RL 缺局部放大新证据 | **R4 共识几何守门 + 循环不变反事实优势 RL（`FrameGuard-RL`）** |

---

## 1. 统一方法框架：FrameGuard-Agent

论文提出 **`FrameGuard-Agent`（Reference-Frame Grounded & Fault-Tolerant Visual Agent）**，由三个紧密耦合的层次组成：

### 1.1 Stage 1 — 循环排列无偏先验与公开参考系解析（Cyclic Prior & Frame Parser）
1. **循环排列无偏读出（Order-Invariant Readout）**：对选项集 $O$（$|O| \in \{2, 4\}$）的全部循环移位排列 $\pi_k \in \mathcal{C}_{|O|}$ 进行前向推理，对齐回原语义选项轴得到无位置偏置先验分布 $p_{\text{raw}}(y \mid I, q)$、预测熵 $H_{\text{raw}}$、胜者投票率 $v_{\text{raw}}$ 与排列间标准差 $\sigma_{\text{raw}}$。
2. **严格防泄漏参考系解析器 $\mathcal{F}_{\text{frame}}(q, O)$**：仅解析公开题干 $q$ 与选项文本 $O$，将空间查询显式映射为：
   - **`egocentric_body`（主体解剖坐标系）**：如 *subject's own left/right, person's left hand, dog's right hind leg*；
   - **`allocentric_screen_image`（画面全局观察者坐标系）**：如 *left/right side of the image/photo/frame*；
   - **`allocentric_screen_relative`（相对参照物的观察者坐标系）**：如 *to the viewer's left/right of the person/body*；
   - **`other_or_ambiguous`**：无法唯一归入上述坐标系的查询，不触发硬几何覆盖。

### 1.2 Stage 2 — 双模式感知工具栈与双参考系几何算子（Dual-Mode Perception & Dual-Frame Operators）
支持同一套推理与 RL 接口下的两种工具部署模式：
- **模式 L（`Pure-Local`，100% 开源零 API 栈）**：
  - 人体：`Grounding DINO` + `RTMW` 生成候选框与关节包络联系表，使用本地缓存 VLM（`Qwen3.5-9B` 或训练校准 `4B`）对候选编号 `{C001, ..., C00K, NONE}` 执行**受限 Token Logit 打分**（彻底消除自由文本 JSON 格式失败）；
  - 动物：`Grounding DINO` 检测主体与目标肢体框 + 本地开源 **`RTMPose-Animal (AP-10K)` ONNX** 提取四足解剖关键点（`left_front_paw`, `right_front_paw`, `left_back_paw`, `right_back_paw` 及对应腕/踝关节包络）。
- **模式 H（`Hybrid-API`，云端增强高上限栈）**：复用已封存核验的 `DINO + RTMW + 云端精细消歧/足端回执`。

在获得感知输出 $(B_{\text{owner}}, B_{\text{target}}, K_{\text{pose}})$ 后，按 $\mathcal{F}_{\text{frame}}(q, O)$ 调度对应符号几何算子：
- **解剖算子 $\mathcal{G}_{\text{ego}}$**：计算目标框与解剖左/右（及前/后）关键点簇的包络命中与归一化距离边际 $m_{\text{ego}} \in [-1, 1]$，并生成结构风险标记 $\text{flags} \subseteq \{\text{clean}, \text{multi\_limb\_overlap}, \text{owner\_ambiguous}, \text{low\_margin}, \text{unavailable}\}$。
- **画面算子 $\mathcal{G}_{\text{alloc}}$**：
  - 对 `allocentric_screen_image`：计算目标中心相对画面水平中线的归一化偏移 $m_{\text{alloc}} = 2(\bar{x}_{\text{target}} - 0.5) \in [-1, 1]$；
  - 对 `allocentric_screen_relative`：计算目标中心相对主体中心（或题干参照框）的归一化水平偏移 $m_{\text{alloc}} = \text{clip}\big((\bar{x}_{\text{target}} - \bar{x}_{\text{owner}}) / \max(0.5 w_{\text{owner}}, 0.05), -1, 1\big)$；当 $|m_{\text{alloc}}| < \tau_{\text{screen}}$ 或框越界/缺失时标记 `low_margin / unavailable`。

### 1.3 Stage 3 — 抗噪双流阅读器与几何守门反事实强化学习（`FrameGuard-RL`）
1. **抗噪证据条件双流 SFT（`R3`，仅在 2,247 训练集微调）**：
   - 将符号算子输出编码为精简结构化自然语言块 `<frame>...</frame><tool_evidence>...</tool_evidence>`，配合 **全局原图 + 目标外扩 35% 局部特写双视图**（解锁原 `P2` 在 `called_fallback` 与 `animal4` 上 `+60` 题的 Oracle 纠错潜力）；
   - 在训练集中对 **20% 工具样本注入可控合成故障**（翻转 `candidate_side`、替换为同图干扰框、随机丢弃姿态）但保持**真实正确选项为监督标签**，训练模型在视觉证据与工具输出明显矛盾时主动**否决错误工具（Fault Veto）**。
2. **共识几何守门 + 反事实循环不变强化学习（`R4`）**：
   - **共识守门（Consensus Guard $\mathcal{M}_{\text{guard}}$）**：当调用前循环视觉全票一致（$v_{\text{raw}} = 1$, 高边际）且与 `clean` 高边际几何算子结论完全一致时，直接锁定该共识答案（0 覆盖退化）；
   - **反事实路由与冲突仲裁 RL**：在非平凡决策域（调用前路由选择 $a_1 \in \{\text{Skip}, \text{Call}\}$ + 调用后 `called_fallback` / `animal4` / `visual ≠ geo` 冲突仲裁 $a_2$）上，最大化**循环排列不变准确率 + 反事实净纠错增益 - 工具调用成本**：
     $$\mathcal{J}(\theta) = \mathbb{E}\left[\frac{1}{|O|}\sum_{\pi \in \mathcal{C}_{|O|}}\mathbb{I}\big(\hat{y}_\theta(\pi) = y^*\big) + \eta\Big(\mathbb{I}(\hat{y}_{\text{post}} = y^*) - \mathbb{I}(\hat{y}_{\text{direct}} = y^*)\Big) - \lambda c(a_1)\right] - \beta D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$
   - 包含两个互补层级并在相同起点、相同曝光与更新步数下严格对比 **`Matched-CE`**：
     - **`R4a`（轻量反事实守门策略梯度 `FrameGuard-Policy-RL`）**：在五折留出多模态特征与双流分数上联合学习“预调用路由 + 抗噪软仲裁权重”，精确计算反事实优势（零采样方差，极速复现 3 种子）；
     - **`R4b`（端到端守门 VLM `FrameGuard-GRPO`）**：从 `R3` 适配器出发，在聚焦困难/冲突池上以 $G=8$、$\beta=0.05$ 及 `15%` 锚点回放更新语言 LoRA，直接对比同预算 `Matched-CE` LoRA。

---

## 2. 全局科研红线与编排规则（Codex 必须逐条遵守）

1. **工作树与历史保护**：
   - 所有新开发在 `/root/nas/spatialframe_tasks/ag-agent-v2`（分支 `research/ag-agent-v2-20261213`，派生自 `ag-agent-paper-v1` 提交 `bb1e354f`）中进行。
   - **严禁修改、删除或覆盖** `/root/nas/spatialframe_tasks/native-joint-evidence-v1`、`/root/nas/spatialframe_tasks/ag-agent-paper-v1` 及历史 `artifacts/runs/` 目录下的任何文件。
2. **严格防泄漏与先封存后开封（Seal-Before-Grade）**：
   - 任何推理、参考系解析、工具选择、路由与仲裁模块**严禁读取** `gold`、样本 ID 语义、物种目录名、配对另一题文本/答案或事后评估指标。
   - 阶段超参与阈值**仅允许在 `2,247` 训练集的 `source_group` 5 折交叉验证上选定**；`556 dev`、`1,107 test` 与 `P5-CrossConsensus` 必须先写出全部预测并生成 `seal.json`（记录每个预测文件 SHA-256），再由独立评分脚本读取答案计分。
3. **全分母与统计显著性口径**：
   - 所有主表报告完整分母（Dev `556`、Official Test `1,107`、双参考系配对全集、`P5-CrossConsensus` 冻结全集），工具失败一律按回退保留在分母中。
   - 同时报告 **Vanilla（原序）** 与 **真实物理排列 Circular（所有循环顺序全对）** 准确率、三种子（`20261125 / 20261126 / 20261127`）逐一整数命中、`Wrong→Right / Right→Wrong` 转移计数，以及按 `source_group` 配对重抽样 **2,000 次**（固定随机种子 `20260920`）的 95% 置信区间。
4. **GPU 与硬件资源纪律**：
   - 始终通过 `conda run -n spatialframe python` 执行；最多占用 **1 张真正空闲的 GPU**（`memory.used < 1000 MiB` 且无其他计算进程，或通过本机 `gpuq` 合法单卡队列），**等待上限 60 秒**；严禁终止他人进程或回退数小时的 CPU 大模型推理。
   - 若当下 4 张 GPU 均繁忙，Codex 必须先完成当前阶段所有纯 CPU 实现、单测、封存特征复算或轻量 CPU 实验，并在 `docs/progress.md` 明确记录待 GPU 就绪的精确单条启动命令后干净退出。
5. **阶段交付四件套**：
   - 每个阶段结束时必须齐全：① `reports/v2_r*/protocol.json` & `seal.json`；② 独立复算回执 `independent_recount.json`（不复用主推理打分函数）；③ 包含本阶段新增单测的全套 `unittest.log`（0 fail, 0 skip）；④ 同一提交更新工作树内的 `docs/progress.md` 与 `docs/file_index.md`。

---

## 3. 分阶段实施路线与验收标准（`R0` → `R6`）

### 阶段 `R0`：新工作区建树、五折锚点冻结与 P5 去循环化共识集封存（纯 CPU）

- **目标**：建立干净的 `ag-agent-v2` 工作树，核验全量上游资产，冻结 `2,247` 训练集标准五折划分与完全无 Gemini 参与定标的 `P5-CrossConsensus` 基准清单（不跑新评测）。
- **Codex 执行内容**：
  1. 从 `/root/nas/spatialframe_tasks/ag-agent-paper-v1`（`bb1e354f`）创建 git worktree `/root/nas/spatialframe_tasks/ag-agent-v2`，新建分支 `research/ag-agent-v2-20261213`。
  2. 编写并运行 `scripts/v2_r0_setup.py` 与 `tests/test_v2_r0_setup.py`：
     - 校验本地缓存模型（`Qwen3.5-4B`、`Qwen3.5-9B`、`grounding-dino-tiny-a2bb814d`、`rtmw`）、三套上游 SFT 适配器及 `P1`–`P6` 关键封存输出的 SHA-256；
     - 在 `2,247` 训练集（`2,246` `source_group`）上按固定种子 `20260920` 生成并封存标准 5 折交叉验证索引 `reports/v2_r0_readiness/train_5fold.json`（确保同 `source_group` 同折、各题型 `human2/animal2/animal4` 分层均衡）；
     - 读取 `p5_collection_20261209T005550Z_pengxingchen-91` 中已封存的 **`GPT-4.1` 独立预标注**与 `p5_gemini_consensus_20261209T051514Z_pengxingchen-91` 中已封存的 **`Kimi-K2.5` 独立标注**，构造**零 Gemini 参与定标**的跨家族共识集清单：
       - `P5-CrossConsensus-Body`（双方在身体题均给出有效且一致语义答案的子集）；
       - `P5-CrossConsensus-Pairs`（双方在同图身体题与画面题**均**给出有效且一致语义答案的完整配对子集）；
       - 显式写入 `evidence_verified: false`、`human_review: null`、`label_provenance: "gpt-4.1_and_kimi-k2.5_strict_consensus_no_gemini"`，并核验与历史 5,853 图零重合。**注意：`R0` 仅封存基准定义与哈希，严禁在此阶段用新方法跑分调参。**
  3. 运行全套 `unittest` 并提交 `R0` 交付记录。
- **Antigravity 验收标准**：工作树干净、`564+` 单测全绿、`train_5fold.json` 零跨折 `source_group` 泄漏、`P5-CrossConsensus` 100% 剔除 Gemini 定标信息且哈希可追溯。

---

### 阶段 `R1`：双参考系符号几何解耦与软校准基座（纯 CPU，复用封存视觉前向）

- **目标**：彻底解决 `P6a` 画面题崩溃（`-18.81 pp`）与同图配对倒退（`-14.21 pp` / `-18.91 pp`），同时验证在双参考系下保持官方 `1,107` 身体题 `85.03%` 无损。
- **Codex 执行内容**：
  1. 实现 `src/mirrorframe/frame_geometry_v2.py` 与 `tests/test_v2_r1_dual_frame.py`：
     - `parse_reference_frame(question, options)`：仅根据公开英文/中文题干词法结构区分 `egocentric_body`、`allocentric_screen_image`（画面左/右侧）、`allocentric_screen_relative`（观察者视角下相对主体的左/右）与 `ambiguous`；单测必须覆盖肯定/否定、主从复合句及无答案/无 ID 隔离契约。
     - 双算子实现：$\mathcal{G}_{\text{ego}}$（复用已审计的关节包络/距离与四足落框，输出方向与连续边际 $m_{\text{ego}}$ 及 `flags`）与 $\mathcal{G}_{\text{alloc}}$（从已封存公开工具回执的 `target_box` / `subject_box` 计算画面横坐标边际 $m_{\text{alloc}}$，不读取任何审核框或金标！）。
  2. 实现 `scripts/v2_r1_evaluate.py` 与独立复算 `scripts/v2_r1_recount.py`：
     - 在 `2,247` 训练集 5 折上校准参考系算子触发阈值（绝不触碰测试/开发金标选阈值）；
     - 先封存盲预测 `seal.json`，再在以下三个基准上完成 4B & 9B 三种子评测与独立复算：
       1. `556 dev` 与 `1,107 official test`（确认 `egocentric_body` 主基准相对原 `Init` `85.55% / 85.03%` 零退化）；
       2. 同图双参考系配对集（在 `P5-312` 及 `P5-CrossConsensus-Pairs` 已封存的 4B/9B 视图分数 + 公开工具框回执上，对比 `SFT-Cyclic`、`R-Marked`、旧 `AG-Agent (Init)` 与新 **`FrameGuard-R1 (Dual-Frame)`** 的 `Body`、`Screen` 及 **`Same-Image Pair Accuracy`（Vanilla & Circular）**）。
- **Antigravity 验收标准**：
  - `1,107 test` 上不低于原 `Init`（或差异在 `±0.1 pp` 以内）；
  - 同图双参考系 **Pair Accuracy** 彻底扭转旧 `Init` 的 `-14.21 pp / -18.91 pp` 暴跌，在 4B 和 9B 上均实现相对 `SFT-Cyclic` 与 `R-Marked` 的**正向净提升**；独立复算与全量单测通过。

---

### 阶段 `R2`：零商业 API 的 `Pure-Local` 开源工具栈升级（CPU + 1× 空闲 GPU）

- **目标**：消除 `P1c Pure-Local (63.85%)` 中 62% 的零样本格式/选框失败，引入本地开源四足动物姿态估计与受限 Logit 候选框打分，建成 **0 API 成本、单题 `< 4 秒`、且准确率大幅超越商业 `Gemini-3.8-Flash` 直答（`70.46%`）** 的纯开源闭环系统。
- **Codex 执行内容**：
  1. **固定版本开源动物姿态权重接入**（`scripts/v2_r2_download_animal_pose.py`）：
     - 下载 `MMPose / RTMLib` 官方公开发布的四足动物关键点模型（优先 `RTMPose-m/l AP-10K` ONNX 固定版本），存入 `/root/nas/model/rtmpose-animal-ap10k/` 并写入含 URL、版本与 SHA-256 的 `manifest.json`；
     - 编写本地推理封装 `src/mirrorframe/animal_pose_local.py`：输入 `Grounding DINO` 检测到的动物主体框裁剪，在本地 ONNX/GPU/CPU 上预测 17 个 AP-10K 解剖关键点（含左/右前爪 `L/R_F_Paw`、左/右后爪 `L/R_B_Paw` 及腕/踝关节与置信度），与 `DINO` 肢体候选框进行解剖归属匹配，输出 $m_{\text{ego}}$ 与 `flags`。
  2. **零格式错误受限 Logit 候选选择器**（`scripts/v2_r2_local_selector.py`）：
     - 针对人体与动物的多候选框消歧（`C001..C00K` + `NONE`），废除旧 `paper_p1_local_tools.py` 的 180-token 自由文本生成，改为使用本地缓存模型（主推 `Qwen3.5-9B`，并对照 `Qwen3.5-4B`）直接读取候选标签 Token 的循环去偏对数概率，保证 **100% 合法结构化输出（0 格式错误）**。
  3. **覆盖全划分的 `Pure-Local v2` 特征采集与盲评**（`scripts/v2_r2_collect.py` & `scripts/v2_r2_eval.py`）：
     - 先在 `2,247` Train、`556` Dev 和 `1,107` Official Test 上采集无金标公开本地工具观察（记录精确 GPU/CPU 秒数，确保 `api_calls == 0`）；
     - 结合三份冻结 SFT（4B 及 9B）完成本地标记视图循环读出、先封存 `seal.json` 再计分，并与旧 `Pure-Local v1 (63.85%)`、`SFT-Cyclic`、`Gemini-3.8-Flash Direct (70.46%)` 严格配对对比。
- **Antigravity 验收标准**：
  - 全程 `api_calls == 0`，格式错误率 `== 0%`；
  - `556 dev` 上相对旧 `Pure-Local v1 (63.85%)` 显著跃升（目标 `≥ 75%+`，且在 `1,107 test` 上显著超越无工具 `SFT-Cyclic 68.71%` 与商业 `Gemini Direct 70.46%`），单题平均耗时 `< 4.5s`。

---

### 阶段 `R3`：抗噪双流证据条件 SFT 与五折 Go/No-Go 门禁（1× 空闲 GPU）

- **目标**：教会 VLM 真正读懂“参考系 + 精简自然语言几何摘要 + 全局/35%局部双视图”，并通过 20% 训练期故障注入赋予 VLM **看图否决错误工具**的能力，解锁 `called_fallback` 与 `animal4` 难题的提分空间。
- **Codex 执行内容**：
  1. **构造无泄漏训练集抗噪双流混合语料**（`scripts/v2_r3_build_data.py`）：
     - 仅使用 `2,247` 训练题，严禁触碰 `dev / test / P5`；
     - 统一紧凑文本模板（取代旧 `P2` 冗长原始 JSON）：
       `<frame>{egocentric_body|allocentric_screen}</frame><evidence>tool_status={ok|low_conf|unavailable}; proposed_option={semantic_text|none}; margin={val:.2f}; flags={clean|overlap|ambiguous}</evidence>`；
     - 视觉输入：有目标框时传入 `[原图, 目标外扩35%特写]`（单图上限 `262,144` 像素），无框时传入 `[原图]`；
     - 三类训练视图混合（监督目标始终为真实正确选项，随机翻转选项排列防槽位偏置）：
       - `40%` 原图无工具视图（保持 `Skip` 直答能力）；
       - `40%` 真实工具（覆盖 `Pure-Local v2` 与 `Hybrid`）清洁双流视图；
       - `20%` **可控故障注入视图**（在真实工具上随机执行：① 左右解剖符号翻转 `flip`；② 替换为同图非重叠干扰候选框 `wrong_box`；③ 置信度压低/置空 `missing`），让模型学会“当 `<evidence>` 与局部特写/全局视觉严重违背时采信视觉而非盲从文本证据”。
  2. **三种子独立微调与五折验证**（`scripts/v2_r3_train.py` & `scripts/v2_r3_oof_eval.py`）：
     - 从三份冻结上游 SFT（`20261125 / 20261126 / 20261127`）各自独立微调 `Evidence-SFT` 适配器（先跑 16 步 smoke 核验梯度、loss 掩码与权重重载，再跑正式训练）；
     - 检验门禁指标（在留出校准与 `P6b` 同构训练扰动折上验证）：
       1. 相比未微调的旧 `P2 (-0.16 pp)`，双流读取不再发生大规模 `Right→Wrong` 格式崩溃，在 `called_fallback ∪ animal4` 上产生正净纠错；
       2. 在 `flip / wrong` 扰动下，回答准确率显著高于硬规则盲从（`33.21% / 43.47%`）。
- **Antigravity 验收标准**：三份适配器权重更新与重载复现核验通过、单测全绿、满足上述抗噪与双流正收益门禁后放行进入 `R4`。

---

### 阶段 `R4`：几何守门反事实强化学习 `FrameGuard-RL` vs 同预算 `Matched-CE`（核心 RL 提分阶段）

- **目标**：在**纯开源 `Pure-Local v2`（Track L）**与**混合高上限 `Hybrid`（Track H）**两条线上，严格证明 **`FrameGuard-RL` 同时显著优于未加 RL 的起点模型（`Init / R1 / R3`）以及严格同起点、同样本曝光、同更新步数的监督对照（`Matched-CE`）**！
- **Codex 执行内容**：
  1. **`R4a` — 反事实循环优势联合路由与抗噪软仲裁策略学习（`scripts/v2_r4a_counterfactual_rl.py`）**：
     - 状态与动作空间：
       - 第一步（调用前公开特征 $s_{\text{pre}}$）：决定 `Skip`（输出无偏原图循环预测，成本 0）或 `Call`（获取工具双流证据，成本 $c=1$）；
       - 第二步（调用后仲裁状态 $s_{\text{post}}$）：基于原图循环分布、证据条件双流循环分布、双参考系几何边际 $|m|$ 及风险标记 `flags`，在 `{采纳几何算子, 采纳双流VLM仲裁, 否决工具回退原图}`（或连续校准门控分布）上采样决策。
     - **共识几何守门**：当 `flags == clean`、$|m| \ge \tau_{\text{guard}}$ 且原图循环赢家与几何算子完全一致时，锁定该共识预测，禁止策略发生逆向改错。
     - **RL vs Matched-CE 严格公平对照**：
       - **RL 臂**：在 `2,247` 训练题 5 折内，直接用每题各动作的真实反事实循环正确率回报 $R_{\text{cyclic}}(i, a) - \lambda c(a)$（同时纳入训练集 20% 故障扰动轨迹的抗噪回报，惩罚盲信错标的 `1→0` 损失）做带 KL 锚定（$\beta = 0.05$）的反事实策略梯度更新；
       - **Matched-CE 臂**：相同网络结构、相同初始化、相同训练折与更新步数，以“使正确答案概率最高的目标动作/选项”做标准交叉熵监督训练。
  2. **`R4b` — 聚焦非守门池的端到端 VLM `FrameGuard-GRPO` vs `Matched-CE` LoRA（`scripts/v2_r4b_vlm_grpo.py`，1× 空闲 GPU）**：
     - 从 `R3` 三份 `Evidence-SFT` 适配器独立初始化 `GRPO` 与 `Matched-CE` 两臂；
     - 仅在非共识守门样本池（`called_fallback` $\cup$ `animal4` $\cup$ `visual ≠ geo` 冲突题，配 `15%` 共识锚点回放）上采样 $G=8$ 条轨迹，奖励函数采用**跨循环排列一致正确率 + 反事实纠错加成**（根除旧 `interactive_grpo_v2` 的单序槽位漂移），KL $\beta = 0.05$；
     - `Matched-CE` 复用完全相同的曝光批次、视图与更新步数优化正确选项交叉熵。
  3. **统一封存与全分母评测（`scripts/v2_r4_eval.py` & `scripts/v2_r4_recount.py`）**：
     - 先封存所有三个种子的 `556 dev` 与 `1,107 official test` 盲预测，再开封计分；
     - 同时汇报 **Track L（`Pure-Local v2`）** 与 **Track H（`Hybrid`）** 下：`SFT-Cyclic` → `Hard-Rule (R1/R2)` → `Evidence-SFT (R3)` → `Matched-CE` → **`FrameGuard-RL`（高准工作点 & 成本平衡工作点）** 的 Vanilla、Circular、调用率、`W→R / R→W` 及 2,000 次来源配对 95% CI。
- **Antigravity 验收标准**：
  - 守门子集上 `Right→Wrong` 退化率严格受控（彻底消除旧 GRPO `-6.44 pp` 崩盘）；
  - 详细核验 `FrameGuard-RL vs Hard-Rule` 与 `FrameGuard-RL vs Matched-CE` 在三种子上的净纠错与 95% CI（尤其在含天然感知噪声的 `Pure-Local`、困难子集 `called_fallback / animal4` 以及成本受限 Pareto 曲线上的优势）；所有正负分项均如实保留，绝不挑种子或回调测试集。

---

### 阶段 `R5`：去循环化独立基准（`P5-CrossConsensus`）双规模一次性终评（CPU + 1× 空闲 GPU）

- **目标**：在 `R0` 已冻结、**0% Gemini 参与定标**的跨家族共识独立测试集 `P5-CrossConsensus`（同时附原 `P5-312` 全集敏感性对照）上，对 `4B` 与 `9B` 全方法栈做一次性先封存后开封盲评。
- **Codex 执行内容**：
  1. 在 `P5` 候选图像上补齐 `Pure-Local v2` 公开工具观察与 `FrameGuard-Agent`（4B / 9B）双流视图前向（复用已有封存的原图、`Gemini Direct`、`GPT-4.1`、`Hybrid` 公开回执，避免重复付费 API 调用！）；
  2. 将 `Base`、`SFT-Single`、`SFT-Cyclic`、`Gemini-3.8-Flash Direct`、`R-Marked`、旧 `AG-Agent (Init)`、新 **`FrameGuard-Local (RL & CE)`**、新 **`FrameGuard-Hybrid (RL & CE)`** 的全部预测写入 `blind/` 并生成 `seal.json`；
  3. 开封评分并运行独立复算 `scripts/v2_r5_recount.py`，分别输出：
     - `Body` 主基准 Vanilla & Circular 准确率；
     - `Screen` 基准与 **`Same-Image Body+Screen Pair Accuracy`**（验证 `R1`+`R4` 在全新独立图源上的双参考系泛化！）。
- **Antigravity 验收标准**：预测封存严格早于读取 `P5-CrossConsensus` 标签、0 新增云端泄漏、跨规模（4B & 9B）双参考系与主指标独立复算 100% 吻合。

---

### 阶段 `R6`：抗故障因果干预复评（`P6b-v2`）、无缓存极速延迟基准（`P6c-v2`）与论文终版材料汇总

- **目标**：定量证明 `FrameGuard-Agent` 已修复旧版在工具故障下的脆弱性，展示 `Pure-Local v2` 的秒级端到端优势，并导出可直接写入顶会 LaTeX 的完整图表资产包。
- **Codex 执行内容**：
  1. **`P6b-v2` 工具故障因果干预对比（`556 dev` 同一扰动集）**：
     - 在与首轮 `P6b` 完全相同的 `clean / remove / flip / wrong` 四条件下，配对比较 `SFT+Overlay`、旧 `AG-Agent (Hard-Override: Flip 33.21%, Wrong 43.47%)`、`FrameGuard + Matched-CE` 与 **`FrameGuard + RL`** 的致错率与视觉否决恢复率（附 2,000 次来源配对 95% CI）。
  2. **`P6c-v2` 单卡 RTX 3090 真实无缓存系统延迟与成本评测（固定 100 题 × 3 种子）**：
     - 增测 **`FrameGuard-Pure-Local`（Always-Call & RL-Routed）** 的真实无缓存端到端单题延迟（P50 / P95）、GPU 显存峰值、Detector/Pose/VLM 分项耗时，与 `Always-Skip (0.82s)`、混合 `Balanced-Pareto (25.54s)`、`Always-Call (37.51s)` 同表并列，形成极具说服力的“秒级零 API 纯开源 vs 云端增强高上限”双层部署图谱。
  3. **论文终版图表与证据总包生成（`scripts/v2_r6_build_paper_bundle.py`）**：
     - 汇总 `R1`–`R6` 全部经独立复算的数据，输出至 `reports/v2_paper_final_bundle/`：
       - `Table1_Main_Results.{md,tex,csv}`：`1,107` Official + `P5-CrossConsensus`（4B & 9B，Vanilla & Circular，含 `Pure-Local` 与 `Hybrid`、强闭源直答、`Matched-CE`、`FrameGuard-RL`）；
       - `Table2_Component_Ablation.{md,tex,csv}`：从 `Base → SFT → +Cyclic → +Mark → +DualFrame Geo → +Evidence-SFT → +FrameGuard-RL` 的逐级净纠错拆解；
       - `Table3_DualFrame_Paired.{md,tex,csv}`：同图 `Body / Screen / Pair Accuracy` 解耦对比（旧 `-14.21 pp` vs 新正向跃升）；
       - `Table4_Causal_Fault_Robustness.{md,tex,csv}`：`clean / remove / flip / wrong` 因果抗毁对比（含 RL vs CE 抗噪差异）；
       - `Table5_System_Latency_Cost.{md,tex,csv}` & `Figure_Pareto_Frontier.png`（300 DPI Pillow 绘制）：RTX 3090 端到端延迟/成本 vs 准确率 Pareto 前沿；
       - `Table6_RL_Diagnosis.{md,tex,csv}`：对比无守门端到端 `GRPO (-6.44 pp)`、仅回退 `RL (+0.36 pp)` 与守门反事实 `FrameGuard-RL` 的机理洞察。
- **Antigravity 验收标准**：全部 6 张总表与图表数字均可由 `scripts/v2_r6_verify_bundle.py` 一键回溯至各阶段封存 `seal.json` 与 `independent_recount.json`，全套 `unittest` 100% 通过，Git 分支状态干净。

---

## 4. 服务器 Codex 调度协议（供规划/验收代理循环调用）

每阶段通过本机 `codex exec` 非交互入口在隔离工作树执行，标准命令模板如下：

```bash
codex exec \
  -C /root/nas/spatialframe_tasks/ag-agent-v2 \
  --add-dir /root/nas/spatialframe \
  --add-dir /root/nas/spatialframe_tasks/ag-agent-paper-v1 \
  --add-dir /root/nas/model \
  --dangerously-bypass-approvals-and-sandbox \
  -o /root/nas/spatialframe_tasks/ag-agent-v2/artifacts/codex_last_message_<STAGE>.txt \
  "<STAGE_FROZEN_PROMPT>"
```

**每阶段验收放行核对单（由 Antigravity 逐项核实后才可触发下一阶段 `codex exec`）**：
- [ ] **只读边界检查**：`ag-agent-paper-v1` 与 `native-joint-evidence-v1` 的 `git status` 仍保持干净无改动；
- [ ] **防泄漏代码审计**：审阅本阶段新增 Python 代码，确认推理/路由/几何函数未读取 `gold`、答案文件、测试集文件名或跨配对答案；
- [ ] **先封存后评分核验**：`seal.json` 绑定的盲预测 SHA-256 与 `independent_recount.json` 输入完全一致；
- [ ] **全量测试通过**：`conda run -n spatialframe python -m unittest discover -s tests -v` 0 失败、0 跳过；
- [ ] **台账同步**：`ag-agent-v2/docs/progress.md` 顶部与 `docs/file_index.md` 已同步更新并完成本分支 Git 提交，且无遗留占卡/等待子进程。
