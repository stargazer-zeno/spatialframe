# MirrorFrame-Agent

用途：身体身份与参考系绑定研究项目的入口。使用方式：新服务器先按迁移指南接管，Codex按AGENTS和当前进度继续，人工通过文件索引与核验页面检查成果。

**当前阶段、完成状态与下一动作以[进度顶部交接摘要](docs/progress.md)为准。** 新服务器使用[共享NAS提示词](docs/next_stage_server_guide.md#共享nas提示词)或[仅GitHub提示词](docs/next_stage_server_guide.md#仅github同步提示词)，不用重新描述整个项目。

**SpatialFrame v4 当前只在接管机推进。** 使用分支 `research/spatialframe-v4-secondary-20261224T102252Z`。模型与数据分开保存，路径、固定版本、可复现命令和验收边界见[本机恢复报告](reports/v4_local_restore/README.md)。本机私有路径及入口见 `artifacts/runs/20261224T105700Z_*_restore/README.local.md`。不再使用 91，历史队列记录只作溯源。

**没有 NAS 的服务器**请先读 [GitHub 独立接管与 CPU 回放](reports/v4_github/README.md)。在工作树根目录运行 `python3 -B -I scripts/v4_github_check.py` 即可核对记录。另见 [12 月 24 日研究汇报](docs/research_update_20261224.md)。

## 主要入口

- [迁移与执行指南](docs/next_stage_server_guide.md)：两种存储场景、Conda、固定模型、运行限制和完成／暂停交接。
- [当前进度](docs/progress.md)：最新状态、资源依赖及下一动作。
- [实施计划](docs/implementation_plan.md)：当前任务与后续顺序。
- [文件介绍索引](docs/file_index.md)：文件用途、入口及目录职责。
- [工作规则](AGENTS.md)：Codex自动执行、精简验证、文件注释和跨服务器交接。
- [实验协议](docs/experiment_protocol.md)、[标注规范](docs/annotation_protocol.md)：研究及数据来源要求。

## 新服务器快速开始

先确认旧机任务已停止写入及本机仓库状态，再按[迁移指南](docs/next_stage_server_guide.md)恢复环境和当前协议指定的模型。共享NAS优先复用可访问产物；仅GitHub同步时区分已保存、可下载、可重建及必须转移的资源。

不同入口的模型路径行为及resume能力不同，冻结实验不能仅靠传入新 `--model` 路径就认定已迁移。诊断入口已实现，具体运行和报告命令见当前进度链接的实验报告；旧语义infer需要options，不能直接传入当前无options问题对。工具定位器仍需真实后端，正式状态trainer不把辅助审核标签视为独立证据。

## 审核数据与页面

[辅助审核页面](artifacts/annotation_assisted_v1/index.html) 和 [原盲标页面](artifacts/annotation/index.html) 保留。根目录启动 `python -m http.server 8765 --bind 127.0.0.1`，远程浏览器使用SSH端口转发。001审核已完成，无需再次逐张标注。

接收结果在 `data/annotations/assisted_reviewed_v1/`，清单记录来源和哈希，pairs为92对/184题，报告列明28条未导出原因。原始提交和完整runs不随Git同步；仅重验完整提交时才需恢复原始文件。就绪检查默认只读，`--out <新路径>`可另存报告；旧readiness文件只作历史参考。

## 目录与历史

`src/` 核心实现；`scripts/` 操作入口；`configs/` 环境/协议；`tests/` 测试；`docs/` 当前指导；`docs/archive/` 历史记录和汇报；`data/` 原始及版本化派生数据；`artifacts/` 页面与运行产物。详细说明见文件索引。

原始 `data/mirrorqa_dedup_v1` 和 `idea` 保持不变。现有test有历史暴露，不作为独立final。历史工程命令和实测结果见 [历史台账](docs/archive/progress_through_20261003.md)，当前操作以迁移指南为准。
