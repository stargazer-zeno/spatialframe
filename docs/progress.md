# 当前进度与续接任务

用途：保存最新可执行状态，供人工与跨服务器Codex快速续接。使用方式：会话开始先读本文；旧日志按需查阅[历史台账](archive/progress_through_20261003.md)。更新日期：2026-10-04。

## 已完成与当前任务

- P0数据审计、模型推理和LoRA smoke完成；这些证明工程可运行，不证明方法有效。
- 120条机器辅助人工审核已接收，92对有效问题（60对train、32对dev）；来源见 `data/annotations/assisted_reviewed_v1/manifest.json`。不重做标注。
- 跨服务器规则、只读就绪检查、迁移指南已实现。新机默认Conda环境+自动下载Qwen3.5-4B，不再要求复制旧机模型。
- **当前阶段进行中：诊断入口、评分与报告页面生成器及38项测试已完成；等待指定目录模型下载和环境安装，随后四组smoke及64题×4组真实dev。** 参数与验收见[迁移指南第3节](next_stage_server_guide.md#3-下一阶段实施任务尚未实现不要直接启动旧infer)。旧infer依赖options，不能直接运行派对文件。
- 本阶段不训练、不扩标、不运行final。后续顺序见[实施计划](implementation_plan.md)。

## 资源与未完成事项

本机Conda环境已创建于 `/opt/conda/envs/spatialframe`，固定模型下载目标 `/root/nas/model`；当前正在安装固定依赖并重试官方固定revision权重，完整权重/模型smoke尚未就绪。最新实时句柄与失败记录见本文末尾，旧默认路径不用于本机运行。

原始审核备份和完整旧runs仍仅在旧机（Git忽略），未转移。当前92对开发诊断不依赖它们；完整原始提交复验或历史运行复查才需要恢复。重新下载模型记录实际commit，不冒充旧权重严格复现。

## 本轮变更与交接

源码基点 `4d59ed12cf3472836373aa45958bc8ee4d9c4ea1`，main分支。用户选择减少重复验证、归档历史保留证据。本轮新增Conda配置、模型下载与统一路径模块；首次下载锁定commit，失败状态保留，重复运行复用缓存。推理/训练/就绪检查路径统一为显式参数→环境变量→项目缓存，保留旧机显式路径兼容。

AGENTS现在按当前任务读取资料，按变化运行必要检查；当前开发不等待未来阶段要求。新增文件索引和文件头说明规范。历史进度与旧实施计划归档，旧汇报及图片移到 `docs/archive/reports/`，引用已调整；原数据、idea、审核文件、实验运行及页面入口不变。仅清理可再生Python字节码缓存。

官方元数据只读检查成功：`Qwen/Qwen3.5-4B` 当前返回revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`、14个文件。本轮未把该查询等同权重下载；运行下载脚本时才记录实际固定revision。详细验证及同步结果在本节追加。

下一服务器命令：按迁移指南创建Conda环境、安装依赖、`python scripts/download_model.py`、`python scripts/check_readiness.py`，然后实现当前诊断任务。遇网络/GPU问题，保存失败并继续独立CPU工作；不要重复进行已经完成的人工审核。

本轮验证结果：在旧机既有`.venv`执行 `python -m unittest discover -s tests -v`，30项全部通过；模型下载、就绪检查、infer、train的--help均可运行。Conda YAML静态解析通过，51个手写配置/代码/文档/测试文件在索引中有记录，本地Markdown链接检查通过，`git diff --check`通过。Conda环境尚未真实创建，完整模型尚未下载，这两项由新机按指南完成。提交前fetch后本地与origin/main领先/落后0/0。

只清理src/scripts/tests内可再生的__pycache__缓存；环境、原始数据、idea、审核记录和实验运行未清理。此次交付准备同步main；最终提交与远程状态以Git引用核验为准。


## 2026-10-03 指定路径诊断开发（进行中）

- 主机 `pengxingchen-91`，分支main，起点 `4285bdb`；原工作区干净。读取用户附件完整要求，当前阶段尚未验收，不训练/扩标。
- 本机指定配置：模型实际目录 `/root/nas/model`（不追加子目录），Conda完整prefix `/opt/conda/envs/spatialframe`。已通过 `conda env create --prefix /opt/conda/envs/spatialframe -f configs/conda-environment.yml` 创建Python 3.10环境；已安装项目、Hub 1.10.1及代理依赖socksio。权重和环境不加入Git。
- 首次GPU检查四张3090都已占用（约20–23GB）；没有启动推理、没有停止其他进程。模型下载及PyTorch cu121安装正在执行，后续必须检查实时进程和日志，不能凭本记录假定仍活跃。日志 `/tmp/spatialframe-download.log`、`/tmp/spatialframe-torch.log`；本轮工具session分别75112、2417。下载第一次缺socksio，补装后按同一脚本/路径重试。
- 实现 `python -m mirrorframe.paired_diagnostic`：四组允许字段白名单、原图数值框点、匿名点(x,y)排序、greedy/关闭thinking/64 token/262144 pixels/固定seed，无adapter。逐题独立模型调用，新run目录，保留原始输出及逐题失败。入口还在开发审查，未运行smoke/dev。
- `conda run --prefix /opt/conda/envs/spatialframe python -m mirrorframe.paired_diagnostic --validate` 通过：184题92对，train120题/dev64题，92张图均读取验证，配对与source_group划分隔离，框点范围检查；哈希与manifest一致。来源独立性仍未证明，evidence_verified=false保留。
- 提示/配置先于dev推理冻结在 `artifacts/paired_diagnostic_v1/protocol.json`，数据校验在同目录data_validation.json。4项诊断专项测试通过（输入元数据变化不影响提示、匿名点排序/缺失、严格输出、最前两对训练smoke选择）。完整测试留待阶段交付。
- `git fetch origin` 因Git HTTPS凭据使用失效VS Code socket而失败，不能声称远程已核验。现有origin/main引用与本地起点相同，但远程实时状态未知。
- 下一步：核验下载/torch进程完成状态；按configs/environment-tested.txt安装其余固定依赖并pip check；完善评分、异常与配对完整性测试、中文报告及只读页面生成器；检查空闲GPU后四组训练smoke，通过再执行64题×4组dev；阶段交付完整测试、commit/push及远程核验。不得把当前CPU实现当作阶段完成。


## 2026-10-04 中断后续接（阶段仍未完成）

- 已确认前一轮两个进程均停止。模型下载真实失败为Xet响应体解码I/O错误，原固定revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` 不变；保留完整/部分缓存，使用 `HF_HUB_DISABLE_XET=1` 重试同一官方目录。
- 当前已重新启动模型下载（工具session53871，PID61626；日志 `/tmp/spatialframe-download-retry.log`）和依赖安装（session40461，PID61647；日志 `/tmp/spatialframe-environment-retry.log`）。后续先核验这些句柄/进程是否仍存在；不要因输出观察超时重启。依赖命令为完整prefix python的 `-m pip install -r configs/environment-tested.txt --extra-index-url https://download.pytorch.org/whl/cu121`，保留torch2.5.1与固定Transformers提交。
- 本次GPU检查2号卡约24126MiB空闲、利用率0%，其余忙；尚未预约，实际推理前必须重查。
- 新增paired_report原始输出复算入口：source_group 2000次bootstrap的单题/body/screen/配对区间，四组纠错/致错与净变化区间，格式/拒答/失败/覆盖率和成本；中文Markdown、紧凑机器指标、逐题错误分析与只读HTML。定位/归属/身份/参考系不足以因果归因时明确未确定。
- 新增dev执行门槛：冻结配置/提示/数据必须匹配；需提供四组完整兼容smoke目录，四组smoke均4条且无格式/推理失败。尚未实际运行任何模型smoke或dev，也没有真实结果报告。
- 新增报告页临时合成失败fixture测试（仅测试临时目录，不是实验结果）：64张图片链接均指向真实可加载文件，评分失败64条正确计零；专项8项通过。全套38项通过（后续源码变化后按相关改动复测，交付再执行完整测试）。
- 下一动作：轮询两个真实进程；完成后pip check、readiness一次；重查GPU并在空闲单卡上运行按pair_id最前两对的A/B/C/D smoke。保持源码不变完成四组，再以--smoke-runs四目录启动四组dev。真实运行完成才生成最终包并做阶段验收。

- 工程检查点提交 `49364be`：四组入口/报告生成器、冻结协议和数据校验、8项新增测试；全套38项再次通过，diff --check通过。`git push origin main` 真实失败：缺GitHub HTTPS用户名/凭据（禁止交互提示）。本地提交已保留，远程未同步，模型/环境/部分下载均未加入Git。

- 末次实时检查：模型进程61626和安装进程61647均存活；模型剩余分片约1.1GiB部分文件，HF读取超时后原进程自动续传，不能启动竞争下载或视为终止。并行同版本cuDNN wheel下载工具session30059，日志 `/tmp/spatialframe-wheel-download.log`，仅下载不修改环境。当前网络较慢并有中断重试。源码及全套38项已通过，真实GPU实验仍为0组。
