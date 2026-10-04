# 跨服务器持续推进与下一阶段执行指南

用途：新服务器用Conda重建环境、自动下载模型并由Codex续接任务。使用方式：首次迁移按第1–2节操作，后续只执行当前任务涉及的步骤；本指南命令从仓库根目录运行。

当前已接收120条人工审核，92对有效问题（60对train、32对dev）；下一阶段为配对基线与感知瓶颈诊断，不重做标注、不立即启动训练。

## 1. 克隆和Conda环境

```bash
git clone https://github.com/stargazer-zeno/spatialframe.git
cd spatialframe
conda env create -f configs/conda-environment.yml
conda activate spatialframe
```

默认环境名spatialframe，Python 3.10；已有同名环境先查看，不删除或强制重建。Conda管理Python/pip，模型依赖由pip安装。已有仓库先保存本地工作，再fetch并按可快进方式更新。没有Conda时先安装适合本机架构的Miniconda/Miniforge，不改动其他用户环境。

先运行 `nvidia-smi` 确认驱动。旧机实测torch 2.5.1+cu121；驱动支持此wheel时：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r configs/environment-tested.txt
python -m pip install -e .
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

依赖快照保留固定Transformers提交。若目标驱动不支持该wheel，安装兼容的PyTorch并记录实际环境；不要反复安装或静默升级其他模型依赖。模型环境和后续RTMLib自动标注环境分开，本阶段无需安装标注工具。无人交互可将命令中的 `python` 替换为 `conda run -n spatialframe python`。旧机`.venv`仍可用于维护，不需要在旧机重装Conda环境。

## 2. 自动下载模型与资源准备

```bash
python scripts/download_model.py
python scripts/check_readiness.py
```

下载默认使用官方 `Qwen/Qwen3.5-4B`，输出到Git忽略的 `artifacts/model_cache/Qwen3.5-4B/`。首次解析main为固定commit，写入 `.spatialframe-download.json` 后开始下载；网络中断后重复同一命令即可复用缓存和原commit。失败目录不会被就绪检查认定为已完成。下载完成记录文件大小与SHA256；重复调用只检查文件存在和大小，不反复读取全量权重做哈希。

可指定位置或revision：

```bash
export SPATIALFRAME_MODEL_DIR=/actual/path/to/Qwen3.5-4B
python scripts/download_model.py --out "$SPATIALFRAME_MODEL_DIR"
# 指定固定revision时：--revision <commit>；不同版本使用新的输出目录。
python scripts/check_readiness.py --model "$SPATIALFRAME_MODEL_DIR"
```

推理、训练和就绪检查统一优先级：`--model` > `SPATIALFRAME_MODEL_DIR` > 默认项目缓存目录；下载脚本对应选项为 `--out`。目录必须由本脚本管理或为空，不覆盖既有未知模型目录。首次下载的模型不假定与旧机权重相同：新运行记录真实commit，同一轮四组使用同一快照，无需等待旧机逐字节比对。官方访问失败时保存失败原因并重试；不静默切换模型、镜像或revision。

| 资源 | 当前阶段要求 | 是否随Git同步 |
|---|---|---|
| 代码、原图、审核派对、文档 | 保留仓库目录结构 | 是 |
| GPU | 一张空闲卡；参考已验证A100 40GB，其他卡先做一次smoke | 否 |
| 内存/磁盘 | 建议32GB内存、40GB可用磁盘，是规划预算 | 否 |
| 模型 | 旧目录约8.8GB，新机默认自动下载，下载缓存可能额外占空间 | 否 |
| 原始审核提交 | 仅重做完整120条提交复验时需要 | 否 |
| 完整旧运行目录 | 仅复查对应历史实验时需要 | 否 |

CPU可先实现诊断入口、校验和报告；GPU只在真实推理前检查。不抢占他人卡，不因旧运行目录缺失推翻历史完成状态。就绪检查默认stdout只读；`--out <新路径>`才保存本机报告，仓库已有readiness是历史快照。GPU候选筛选为至少24000MiB空闲且利用率≤5%，只是保守建议，不是最低显存要求或预约。真实加载仍需兼容性smoke。

已接收92对数据可直接用于开发；可选恢复原始审核文件时，将其复制到manifest指定的submissions路径，SHA256应为 `112c20760b4874f07826f31a3bf35e5c6b5e24bff17e744208e252c9fca50675`。旧机模型复制也可作为备用方式，但必须完整复制并记录来源，不能冒充已下载的官方commit。私有提交、完整runs、模型、环境均不因Git push而备份。

官方参考：[Conda环境创建](https://docs.conda.io/projects/conda/en/stable/commands/env/create.html)、[Hub下载及revision](https://huggingface.co/docs/huggingface_hub/en/guides/download)、[模型仓库](https://huggingface.co/Qwen/Qwen3.5-4B)。

## 3. 配对诊断实施与验收

现有 `mirrorframe.cli infer` 依赖 `options`，当前审核派对数据不含该字段；不能将它直接用于本轮诊断，也不能为适配旧接口加入历史答案。独立入口已实现为 `python -m mirrorframe.paired_diagnostic`，报告入口为 `python -m mirrorframe.paired_report`；实际状态见[进度](progress.md)。

1. **冻结协议与数据。** 使用 `data/annotations/assisted_reviewed_v1/pairs.jsonl`；核对哈希、92对完整性、60/32划分、source_group隔离和原图可用性。保留数据来源未知的限制，不把当前分组当作已证明的来源独立性。模型输入只含图像、当前问题与当前组允许的观察；ID/路径仅供调度，不进入提示。评分标签另存。
2. **实现四组对照。** A原图；B原图+目标框；C再加主体框；D再加问题对应的两个匿名肩/髋锚点。框点均来自已审核辅助数据，属于感知诊断，不是实际定位器收益。使用原图像素坐标，固定提示，锚点按(x,y)排序，不给left/right名称、人体身份、完整审核记录或配对另一题。四组均使用同一张原图，B/C/D以数值坐标提供额外观察，不另加图像视图。
3. **固定运行配置。** 本地同一Qwen3.5-4B，无adapter；greedy生成，关闭thinking，max_pixels=262144，max_new_tokens=64，seed=20260920；输出JSON字段semantic_answer，允许left/right/unknown。不提供选项。先按pair_id排序选择最前两对训练样本执行四组smoke，再对32对dev的64题逐题独立运行四组。不得根据dev结果反复调提示后仍报告同一协议。
4. **保存与容错。** 每组唯一run ID含UTC时间、host标识和组名，保留源码/输入/模型/环境/提示哈希、逐题原始返回、token、耗时与显存。非法JSON、unknown、推理失败如实记录，不按gold修复。OOM先处理资源并新建运行，不自动换模型/量化/缩减预算。现有runner无断点恢复；新入口默认同样不覆盖旧目录，中断后保留部分结果并新run重跑。
5. **评分与诊断。** 报告64题单题正确率、body/screen分项、32对两题均正确率、2000次source_group bootstrap区间、纠错/致错、格式失败、覆盖率及资源成本。对比A→B、B→C、C→D及A→D。定位、归属、身份、参考系错误仅在证据充分时归因，其他保留未确定；推断不当作独立真值。维持evidence_verified=false。
6. **最终核验包。** 新版静态HTML核验页展示32对原图、允许的观察、四组输出和评分，可筛选错误/改善/退化；配套Markdown报告、机器可读指标、运行索引及下一步建议。页面只读，不改写人工标注。可用 `python3 -m http.server 8765 --bind 127.0.0.1`，从本机通过SSH转发端口访问；不要默认对公网开放。用户只需最终核验结果。

验收：四组各64条预测或明确失败记录、可复算指标、输入防泄漏测试、匿名点排序/配对完整性/缺失与非法预测计分测试、全套单元测试通过、核验页图片可加载、最新进度和运行索引齐全。若整组模型无法运行，阶段保持未完成；没有正向收益不妨碍完成真实诊断。真实定位器Agent接入、320/80扩标、辅助状态SFT、GRPO和独立final属于后续阶段，不在本轮自动扩大范围。

## 4. 每次交接的持久记录

`docs/progress.md` 顶部写当前阶段和下一动作，末尾追加实际执行日志；不要只依赖聊天上下文。每轮记录：

- 分支、源码commit、主机标识、阶段状态、已完成命令和验证结果。
- 数据/模型/配置身份、运行ID、产物路径及校验清单；大文件的实际传输位置与状态。尚未上传必须明确写出。
- 中断点、失败原因、资源依赖、必要的人类输入、下一条可执行任务及验收标准。

代码、紧凑报告/指标/运行索引进入Git；权重、完整运行目录、私有提交仍在独立存储。下一阶段把小型审阅产物放在受Git管理的版本化目录，运行索引指向完整记录。提交前检查差异，禁止顺手加入无关或私有文件。提交并push后用 `git ls-remote origin refs/heads/main` 与本地commit核对（工作分支则替换分支名）。如推送失败保留本地提交并记录原因，不报告迁移完成。

## 5. 新服务器Codex启动消息

> 阅读AGENTS.md、迁移指南和最新进度，检查Git状态及本机资源（默认Conda与自动下载模型），继续完成“32对开发集配对基线与感知瓶颈诊断”。按指南实现缺失入口，自动完成可执行工作、测试、报告和核验页，阶段完成后同步GitHub。我只做最终结果核验。缺少GPU时先完成CPU侧工作并记录依赖；不要重做已接收标注，不要扩大到训练或独立final。

这段消息用于启动当前会话；规则和交接文档负责保存上下文，不会自动在无人启动的服务器上创建常驻任务。跨会话继续时仍先检查最新进度，避免重复实验。

## 6. 本机配置（2026-10-04）

本机环境为 `/opt/conda/envs/spatialframe`，模型集合目录 `/root/nas/model`，权重保存于 `/root/nas/model/Qwen3.5-4B`。这些是本机路径，不要求其他服务器照搬。下载CLI对新的集合目录创建模型名称子目录，已有受管理平铺下载保持原布局；加载/就绪检查可解析集合目录。

```bash
conda env create --prefix /opt/conda/envs/spatialframe -f configs/conda-environment.yml
conda run --prefix /opt/conda/envs/spatialframe python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
conda run --prefix /opt/conda/envs/spatialframe python -m pip install -r configs/environment-tested.txt
conda run --prefix /opt/conda/envs/spatialframe python -m pip install -e . 'httpx[socks]'
export SPATIALFRAME_MODEL_DIR=/root/nas/model
conda run --prefix /opt/conda/envs/spatialframe python scripts/download_model.py --out /root/nas/model
conda run --prefix /opt/conda/envs/spatialframe python scripts/check_readiness.py --model /root/nas/model
```

`httpx[socks]` 是本机代理依赖。首次四组smoke按A/B/C/D分别运行（每次使用GPU前复查空闲卡；下方2仅为本轮候选）：

```bash
CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python -m mirrorframe.paired_diagnostic --model /root/nas/model --split smoke --group A
# B/C/D同上，仅改group。通过后运行dev，每组提供同一套四个smoke目录：
CUDA_VISIBLE_DEVICES=2 conda run --no-capture-output --prefix /opt/conda/envs/spatialframe python -m mirrorframe.paired_diagnostic --model /root/nas/model --split dev --group A --smoke-runs SMOKE_A SMOKE_B SMOKE_C SMOKE_D
# B/C/D同上。报告：
conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.paired_report --runs DEV_A DEV_B DEV_C DEV_D --out artifacts/paired_diagnostic_v3/results
```

v2修正历史v1从配对审核文本选锚点的实现，现仅解析当前问题；不读取配对另一题来构建观察。冻结文件为 `artifacts/paired_diagnostic_v2/protocol.json`，不覆盖v1历史记录。输入保持原图及数值坐标；核验页叠图仅供人查看，不输入模型。

本机浏览器核验使用可选 `playwright==1.63.0` 和Chromium 153.0.8010.12。系统缺失库仅解压到 `/root/.cache/spatialframe-browser-deps`，未安装系统包；版本和校验和见 `artifacts/paired_diagnostic_v2/browser_environment.json`。启动回环静态服务后执行：

```bash
LD_LIBRARY_PATH=/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu conda run --prefix /opt/conda/envs/spatialframe python scripts/check_diagnostic_review.py --url http://127.0.0.1:8765/artifacts/paired_diagnostic_v3/results/review.html --out artifacts/paired_diagnostic_v3/results/browser_verification.json
```

检查器验证64题、32张原图实际解码、四类筛选及辅助叠图；仅测试生成页，不创建或提交人工标注。

v2训练smoke A的4条输出均带代码围栏，严格评分判格式失败且未启动dev。v3仅在提示中明确禁止Markdown/代码围栏，冻结于artifacts/paired_diagnostic_v3/protocol.json；预算、严格评分及数据不变。v2失败原始输出见artifacts/paired_diagnostic_v2/failed_smoke_index.json。当前入口执行v3。

## 九组叠图交付与中文核验字体

当前完成的九组真实叠图对照、复算及跨服务器PNG重建命令见[最终分析](overlay_diagnostic_v1_report.md)，不要重启已完成的推理。模型/完整runs不随Git迁移；PNG可从原图按冻结SHA重建。

本机Chromium核验额外使用用户级 `WenQuanYi Micro Hei` 字体，位置 `/root/.local/share/fonts/spatialframe/wqy-microhei.ttc`。Ubuntu包仅解压、未安装系统包；官方URL、版本和SHA见[字体记录](../artifacts/overlay_diagnostic_v1/browser_font_setup.json)。迁移后若要运行同一browser验收，应按该记录取得并核验字体，解压到用户字体目录，执行 `fc-cache`，再按最终分析中的核验脚本检查。Python推理与原始图片不依赖该字体。
