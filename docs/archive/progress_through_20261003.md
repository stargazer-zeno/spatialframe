# 执行台账

用途：保留2026-10-03整理前的完整历史记录。使用方式：仅供追溯；当前执行以docs/progress.md及现行实施计划为准，文内旧路径和命令是历史信息。

更新：2026-10-03。**P0完成；机器辅助试点120条人工审核全部校验通过，导出92对问题（60对train、32对dev）。当前下一步为配对基线与感知瓶颈诊断；P2–P5未完成。**

跨服务器续接规则与迁移指南已完成，见 `AGENTS.md` 和 `docs/next_stage_server_guide.md`。下一服务器先恢复模型/环境，再实现诊断入口并运行32对开发集；本机GPU繁忙，未启动本轮模型实验。

当前默认开发路线为自动预标注、助手监督、用户最终审核。最新来源和统计见 `data/annotations/assisted_reviewed_v1/manifest.json`，执行顺序见本文末尾。下列2026-09-20记录保留为历史，不再将双人从零标注作为辅助开发分支的前置依赖。

## 2026-09-20历史记录

## 本轮完成

| 项目 | 状态 | 证据 |
|---|---|---|
| 全量数据完整性／分组检查 | 通过 | `artifacts/audit/audit.json`，5470图可解码、哈希一致、无字节重复 |
| 当前test历史暴露检查 | 已记录限制 | 778来自旧train、95来自旧val、222来自旧test |
| 近重复候选筛查 | 已运行，非人工复核 | dHash原图及水平翻转距离≤4，0候选；不证明不存在其他近重复 |
| 项目代码与文档 | 已建立 | 数据、标注、评估、类型化语义、真实工具、Agent循环、HF模型、LoRA训练 |
| 隔离环境 | 已验证 | `.venv`继承现有模型环境，仅新增项目包与PEFT；`artifacts/environment.json`记录源码commit |
| 120张盲标注试点 | 已生成 | `data/pilot_v1`，80train/40dev，上下肢各半，不依据gold抽样 |
| 标注页面 | 已生成 | `artifacts/annotation/index.html`；无gold，坐标映射、保存和导出 |
| 双人检查与问题对导出 | 已实现并测试 | `review`、`export-pairs`；仍需人工裁决记录 |
| 语义模型推理 | 已实测 | Qwen3.5-4B，GPU3，视觉上限262144像素 |
| 3步LoRA与适配器重载 | 通过 | `p0_lora_smoke`、`p0_adapter_reload`；3,637,248可训练参数 |
| 正式证据／工具策略训练 | 未启动 | 缺独立证据标注与校准定位器；不是语义smoke的别名 |
| GRPO／独立final／论文结论 | 未启动 | 依赖P1–P4的实际证据 |

## 实测与失败记录

三步语义LoRA训练loss为0.13153、0.13455、0.09813，训练循环约3.92秒，峰值分配显存16,386,790,400字节（约15.3GiB）。包含模型加载的总运行更长。该结果仅证明能完成反向传播与保存，不证明学习有效。
模型缺少可选线性注意力加速核，当前使用PyTorch回退路径；不修改共享环境以安装加速核。

初版语义提示允许全部六类答案，40题dev准确率16/40，15个格式／答案域失败被旧统计代码误列为拒答。已修复统计：旧原始预测保留，重算结果另存`metrics_recomputed.json`。后续提示仅提供按字典序排列的语义答案域，不提供选项字母和排列。

修订后的开发基线`p1_semantic_dev40_v1`为17/40（42.5%，源图bootstrap 95%区间27.5%–57.5%），7个格式／接口失败，0个有效unknown拒答。仅为40张已有开发图的起点，不是完整MirrorQA成绩，更不是方法增益。两个提示版本不能作为同协议复现实验。

初版Agent两题smoke均未通过结构约束：模型将body_identity写成人名或“right hand”，并产生与原图像素范围不符的框。代码拒绝这些输出；没有将其包装为可靠身份证据，也没有凭空补工具结果。此运行没有自主调用工具，不能作为工具收益证明。实际裁剪、坐标回映和真实返回接入由集成测试验证；后续需状态与动作训练。

## 当前必须补充的输入

1. 两份独立标注：`data/annotations/submissions/rater_a.jsonl`、`rater_b.jsonl`。可用其他编号，但运行review时显式指定对应路径。
2. 人工裁决：`data/annotations/adjudicated_v1.jsonl`，含双人来源和两个同目标问题的合法性确认。
3. 试点标注耗时与分歧原因，用于修正扩大到320/80及最终集的预算。
4. 人体姿态定位器权重与校准结果；现在的定位器接口明确不可用，不以VLM回答或gold冒充工具预测。

## 后续执行顺序

1. 按`docs/annotation_protocol.md`完成双人盲标注并执行review；先处理身份一致性和题目歧义。
2. 完成人工裁决并export-pairs，验收身份一致率≥95%及配对合法性。
3. 用无侧别目标框／主体框／关节点做诊断，确定视觉、归属、身份或参考系哪个瓶颈值得训练。
4. 校准人体定位器、实际执行候选动作；先验证固定工具能否修复错误。
5. 根据证据进入状态SFT和工具轨迹SFT，补齐公平结构化对照。GRPO在门槛通过后再实现。
6. 独立final采集按`docs/final_collection.md`开展，不读取最终结果调参。

就绪检查命令：`.venv/bin/python scripts/check_readiness.py`。检查仅报告已存在产物，不能替代人工核验。

## 复现入口

完整命令见README。所有实测使用本地`/home/ALLYOUNEED/Qwen3.5-4B`、单物理GPU3，无外部模型API调用。新一轮实验先检查GPU占用。
本轮测试结果见`artifacts/verification.json`；模型运行目录为`artifacts/runs`。最终交付不把待办阶段写成完成。

## 2026-09-22：导师汇报整理


已生成 `report/项目进展汇报_20260922.md`，说明方案收敛、当前阶段、40题开发结果、训练验证及后续依赖；附两张原始实验图片，分别展示侧别错误与格式失败。数字核对采用 `metrics_recomputed.json`，图片副本与原图SHA256一致，全部相对链接已检查。本次仅新增汇报材料，未修改数据、模型、评分代码或运行新实验，研究阶段仍为P1待独立人工标注。

## 2026-10-03：初始化版本管理

用户指定远程仓库 `https://github.com/stargazer-zeno/spatialframe.git` 并授权初始化、提交和同步当前项目。检查确认本地原无 `.git`，远程 `git ls-remote` 无引用；已执行 `git init -b main`、`git remote add origin` 和 `git fetch origin`。首次检查共5527个待跟踪文件、767395564字节，最大单文件约13.5 MB，常见私钥及令牌标记检查无命中。沿用 `.gitignore`，虚拟环境、实验运行目录、工具视图、人工提交和私有最终集均不提交；本地数据及原始idea文件保留。本次没有修改研究代码或数据，未运行研究测试，研究阶段和人工输入依赖不变。沙箱启动及编辑工具因bwrap失败，后续命令经批准在沙箱外执行。下一步创建首次提交并推送 `main`，再核验远程引用和工作区状态；实际推送结果以Git远程引用为准。

同步结果：首次提交 `45ecc01a343e5cfd8ca138500794b15fa876829c` 已通过 `git push -u origin main` 成功上传，已建立上游跟踪。随后 `git fetch origin` 和 `git pull --ff-only` 成功，提示 Already up to date；本地HEAD与GitHub main引用一致，领先/落后计数为0/0，工作区干净。首次图片上传耗时较长但正常完成。此记录作为后续文档提交同步；后续开发继续遵循原有研究门槛，人工标注依赖不变。

## 2026-10-03：机器辅助标注实施（用户已授权的新试点路线）

用户选择本地工具优先、助手复核候选、用户逐张审核120张。已实现独立的 `assisted_single_human_v1` 数据/校验/配对导出与审核页面，不覆写原盲标页面或其localStorage。新路线不冒充双人独立证据；正式状态训练、独立final和原P1一致率验收仍未完成。

实际工具：隔离环境 `/tmp/spatialframe-annotation-env`，RTMLib 0.0.16 + ONNX Runtime 1.30.0，Wholebody balanced（YOLOX人物检测、RTMW全身关键点），CPU运行。GPU检查发现8卡均有显存占用、6卡高利用率，本轮未使用GPU、未停止他人任务。依赖快照 `configs/annotation-tools-tested.txt`。Grounding DINO tiny使用公开权重固定revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`，同样CPU运行。

失败与恢复：Grounding运行v1缺socksio，v2镜像连接失败，v3官方Hub客户端加载失败，三轮逐样本错误均保留；随后通过官方固定revision地址下载公开文件并本地加载，v4已获得真实候选。姿态初次12张smoke为上肢；随后运行固定6上肢+6下肢smoke_v2，12/12正常返回，才运行full_v1。浏览器初次缺共享库，用apt download解压到 `/tmp/spatialframe-browser-libs/root`，没有改动系统库；真实交互测试发现一个HTML选项拼写错误，已修复。

助手已检查全部120张原图联系表和姿态叠图；局部放大核对了鸟遮挡、马遮挡与雪板持握案例。机器视觉候选保存在 `data/annotations/assisted_pilot_v1/visual_review.tsv`，关节清除等修订保存在 `visual_overrides.json`。部分题目有运动类型表述错误，部分姿态侧别有冲突；保留疑难原因和unknown。口袋内、马后方、水下不可见目标不补造框。上述均为机器判断，尚无本轮人工批准。

主要命令：

```bash
python3 -m venv /tmp/spatialframe-annotation-env
/tmp/spatialframe-annotation-env/bin/pip install rtmlib onnxruntime opencv-python-headless
/tmp/spatialframe-annotation-env/bin/python scripts/annotation/run_pose.py --out artifacts/runs/assisted_pose_20261003_smoke_v2 --limit 12
/tmp/spatialframe-annotation-env/bin/python scripts/annotation/run_pose.py --out artifacts/runs/assisted_pose_20261003_full_v1
.venv/bin/python scripts/annotation/run_grounding.py --model /tmp/spatialframe-grounding-dino-tiny --out artifacts/runs/assisted_grounding_20261003_v4
```

后续复现公开权重下载使用 `scripts/annotation/download_grounding.py --out <新的模型目录>`；原下载辅助脚本位于/tmp，已将固定revision下载逻辑纳入项目。新运行必须使用新ID。各工具run.json含权重SHA256，正式全量工具运行另有source.py快照。网页初步测试通过：120图可解码、确认/刷新恢复、修改撤销、历史保留、框点拖动、导出导入和旧存储保留；最终包检查结果另记下文。

本轮交付完成：RTMLib full_v1与Grounding DINO v4均120/120正常返回（返回正常不代表检测正确）；匹配到姿态候选110张，预填侧别82张，unknown 38张，3张不可见目标留空。96张具有双侧锚点候选，仍需人工检查可见性、题意和中线条件，不能报告为96对已验证问题。所有120张status=pending，人工审核数0。最终审核包 `data/annotations/assisted_pilot_v1/review_packet.jsonl`，packet_id=`assisted_v1_a0b4a3a9dc79971e`。

网页入口：`http://127.0.0.1:8765/artifacts/annotation_assisted_v1/index.html`，HTTP 200已核验；沿用先前用户要求启动的回环静态服务。异地浏览器需转发8765端口。输入审核编号，逐张确认/修正，结束导出JSONL；原盲标页及其记录保留。若服务停止，从项目根目录运行 `python3 -m http.server 8765 --bind 127.0.0.1`。

最终生成与验证命令：

```bash
.venv/bin/python scripts/annotation/build_packet.py --pose artifacts/runs/assisted_pose_20261003_full_v1/predictions.jsonl --grounding artifacts/runs/assisted_grounding_20261003_v4/predictions.jsonl --out data/annotations/assisted_pilot_v1/review_packet.jsonl
.venv/bin/python -m mirrorframe.assisted ui --packet data/annotations/assisted_pilot_v1/review_packet.jsonl --out artifacts/annotation_assisted_v1
.venv/bin/python scripts/annotation/render_review.py --packet data/annotations/assisted_pilot_v1/review_packet.jsonl --out artifacts/runs/assisted_packet_20261003_v1/overlays
FONTCONFIG_FILE=/tmp/spatialframe-fonts.conf LD_LIBRARY_PATH=/tmp/spatialframe-browser-libs/root/usr/lib/x86_64-linux-gnu .venv/bin/python scripts/annotation/check_browser.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/check_readiness.py
```

19项单元/集成测试全部通过；最终Chromium交互测试通过并拒绝篡改机器来源的导入。浏览器测试使用隔离context和browser_test_only编号，测试导出仅位于/tmp，不计入用户提交。完整验证、最终源码快照和叠图保存在 `artifacts/runs/assisted_packet_20261003_v1/`，页面测试摘要为 `artifacts/annotation_assisted_v1/browser_verification.json`。工具失败运行均未删除；原始数据与idea未修改。本轮没有训练模型，没有将该预标注姿态后端标为已校准的Agent工具。

待用户输入：逐张检查后导出的JSONL，放入 `data/annotations/assisted_pilot_v1/submissions/`。下一会话先运行就绪检查，再按README的 `mirrorframe.assisted review` 校验，报告有效审核数、修改比例和疑难项；有效且题意确认的记录可通过独立辅助导出入口生成配对。未经逐张确认的记录不能升级为已审核；正式状态训练、定位器独立校准、原P1一致率、P2–P5及独立final继续保持未完成。

## 2026-10-03：接收001审核并建立下一会话入口

用户确认审核完成并指定后续沿用当前自动化方法。原备份 `temp/001_assisted_v1_a0b4a3a9dc79971e.jsonl` 已原样归档至 `data/annotations/assisted_pilot_v1/submissions/`，未改写用户记录；SHA256为 `112c20760b4874f07826f31a3bf35e5c6b5e24bff17e744208e252c9fca50675`。原始备份/提交依照Git忽略规则留在本机，版本化派生数据和来源摘要纳入仓库。

实际执行 `mirrorframe.assisted.review_file` 和 `export_reviewed_pairs`，输出至新目录 `data/annotations/assisted_reviewed_v1/`。120/120记录通过完整ID覆盖、机器来源不可变、确认快照、字段与坐标校验；120条确认配对题意，118条可回答。92对通过配对导出：60对train、32对dev，共184题。排除28条：25条缺少可见锚点，2条不可回答，1条靠近画面中线；不会为凑满120对补造关节点。

74条相对初始预填有字段变化，其中identity44、visibility28、answerable36、target_box35、keypoints44；统计包括unknown补全等，不能等同自动标注错误率。用户反馈“几乎全对”作为使用反馈记录，未转为独立准确率。所有派生标签保留 `assisted_single_human_v1`、`machine_assisted_human_reviewed`、`evidence_verified=false`。就绪检查已确认all_reviewed=true、pending_inputs为空；正式独立证据训练及final仍未就绪。

当前待办（按顺序）：

1. 冻结本版92对清单与辅助标签诊断协议；核验train/dev源图组隔离，构建排除答案/身份/来源元数据的推理输入，使用新run ID建立32对dev的单题和配对基线。
2. 对比原图、无侧别目标框/主体框、允许的无侧别几何观察，分类定位、归属、身份、参考系及格式错误。不能把带left/right名称的关键点作为无侧别输入直接泄漏身份。
3. 将真实定位工具接入Agent并审计失败和预算，先验证固定工具收益；辅助审核数据上的工具一致性不作为独立校准准确率。
4. 有可修复错误后扩展320/80开发标注，沿用自动预标注与最终人工审核；为辅助标签状态SFT实现独立协议与来源检查，不绕过现有正式证据trainer门槛。
5. 再按证据推进轨迹SFT、条件性GRPO及新源独立final，未通过门槛不标为完成。

本轮不启动训练或新增GPU实验。仓库同步已获用户明确授权；提交包含本次审核派生数据、此前自动标注工具/页面与测试、协议和进度。

验证：`.venv/bin/python -m unittest discover -s tests -v`，19项全部通过；`.venv/bin/python scripts/check_readiness.py` 返回120条有效审核、无当前人工输入等待。`git fetch origin` 后提交前领先/落后0/0。

## 2026-10-03：跨服务器持续执行交接

用户授权通过GitHub跨服务器续接，由Codex自动推进已授权阶段，用户只做最终核验。已扩展AGENTS规则（会话读取顺序、单任务单服务器、路径可移植、运行ID、保存中断、提交推送和交接责任），新增 `docs/next_stage_server_guide.md`，README提供入口。指南区分现有命令和待实现诊断入口，列明模型/原始审核/完整运行等非Git产物的传输与校验；不把Git push当作这些文件的备份。

本轮源码基点 `911d9ed97e9764ceea5bb0cbd285382ae204fe23`，分支main，主机gpu-8xa100。未创建实验run，未使用GPU。就绪检查重构到 `mirrorframe.readiness`：历史完成记录、已接收数据验证、原始提交复验、本机资源分别报告；默认stdout只读，显式--out保存且拒绝覆盖。为已接收manifest增加派对数据和审核报告SHA256，未修改任何人工记录或配对标签。通过哈希、ID覆盖、92对完整性、60/32划分、source_group隔离和图像存在性检查；历史readiness快照保留。

验证命令：`.venv/bin/python -m unittest discover -s tests -v`；`.venv/bin/python scripts/check_readiness.py --model /home/ALLYOUNEED/Qwen3.5-4B`；`git diff --check`。新增迁移无私有提交/旧运行、缺模型、忙GPU、哈希不符、源组跨划分、GPU工具缺失测试。实机检查：派对数据有效、原始审核复验通过、CPU准备就绪；8卡均仅余2776MiB且利用率95–100%，无空闲推理候选。缺GPU是资源依赖，未要求重新人工标注。

待迁移：模型完整目录约8.8GB（仍在旧机 `/home/ALLYOUNEED/Qwen3.5-4B`，尚未转移）；可选原始审核归档见accepted manifest（仍在本机，尚未转移）；旧完整实验同样未转移。模型内容哈希清单尚未生成，指南提供生成/验证命令；不得将未实做的传输或校验写为完成。下一服务器执行克隆/环境安装/模型复制校验/只读就绪检查；随后按指南完成四组基线诊断入口、smoke、64题×4组推理与结果核验包。CPU侧实现可以先行，诊断阶段尚未完成，不启动训练/扩标/final。

本轮将以上代码、测试、哈希清单与文档一起提交推送main；远程同步以最终Git引用核验为准。后续每次交接记录真实提交及未同步产物。

最终验证：24项单元/集成测试全部通过，`git diff --check`无错误；提交前fetch确认本地与origin/main领先/落后0/0。
