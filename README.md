# MirrorFrame-Agent

身体身份与参考系绑定的证据引导研究项目。目标是方法论文及可复现实验。

**当前状态：P0完成；P1的120张机器辅助标注已通过用户审核校验，导出92对问题（60对train、32对dev）；下一步开展配对基线和感知瓶颈诊断。尚无经独立验证的方法增益。**
原始数据位于 `data/mirrorqa_dedup_v1`，保持不变。现有 test 有历史训练暴露，不能作为新独立 final。

## 从这里开始

- [跨服务器续接与下一阶段指南](docs/next_stage_server_guide.md)：新服务器安装、资源迁移、Codex续接指令和诊断验收。

- [实施计划](docs/implementation_plan.md)：研究问题、阶段门槛、12–16 周路线。
- [执行台账](docs/progress.md)：已完成、当前证据、下一步。
- [标注规范](docs/annotation_protocol.md)：当前机器辅助审核路线，以及独立标注与裁决要求。
- [标注页面](artifacts/annotation/index.html)：浏览器打开；相对图片路径要求保留项目目录结构。
- [实验协议](docs/experiment_protocol.md)：预算、指标、泄漏控制和 final 冻结。
- [文献对照](docs/literature.md)：创新边界与官方来源。
- [更新架构图](docs/architecture.md)：以可维护 Mermaid 表达，不改写原始示意图。

## 环境

当前机器已创建 `.venv`，继承现有 Python/PyTorch 环境，仅在项目环境安装 PEFT 和本项目。
实测依赖与运行参数随实验写入 `artifacts/runs/*/run.json` / `training.json`，环境快照见 `artifacts/environment.json`。
移植时使用 Python 3.10+，先安装适合 CUDA 的 PyTorch，再安装本项目及兼容的 Transformers/PEFT。
`pyproject.toml` 是依赖范围，环境快照才是本次复现版本；开发版 Transformers 需要相同源码版本。

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m mirrorframe.cli audit
.venv/bin/python -m mirrorframe.cli pilot
.venv/bin/python -m mirrorframe.cli annotation-ui
```

`pilot` 固定种子按已有 train/val 与上下肢分层，输出80张训练、40张开发样本。它们均是开发数据。
`gold_private.jsonl` 仅供离线训练和评分；盲标注页面没有嵌入该文件或历史答案。

```bash
# 先确认 GPU 空闲；3 是本次实测使用的物理编号，不保证以后仍空闲。
CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -m mirrorframe.cli infer --split dev \
  --out artifacts/runs/new_semantic_dev --max-new-tokens 64

CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -m mirrorframe.train --steps 3 \
  --out artifacts/runs/new_lora_smoke

CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python -m mirrorframe.cli infer --split dev --limit 4 \
  --adapter artifacts/runs/new_lora_smoke/adapter \
  --out artifacts/runs/new_adapter_smoke
```

模型默认读取 `/home/ALLYOUNEED/Qwen3.5-4B`；换机器时用 `--model` 指定。每次实验必须使用新的输出目录。
`--mode agent` 启用实际裁剪和叠图；`--mode agent-no-tools` 使用相同状态协议禁用工具。
部位定位后端尚未校准，当前返回明确的 `locator_unavailable`，不会伪造结果。

## 人工核验后的操作

```bash
.venv/bin/python -m mirrorframe.cli review \
  --packet data/pilot_v1/blind_packet.jsonl \
  --a data/annotations/submissions/rater_a.jsonl \
  --b data/annotations/submissions/rater_b.jsonl \
  --out artifacts/annotation/agreement.json

.venv/bin/python -m mirrorframe.cli export-pairs \
  --adjudicated data/annotations/adjudicated_v1.jsonl \
  --out data/annotations/pairs_v1.jsonl
```

标注未通过时，不启动正式状态／工具轨迹训练。三步训练仅验证语义 SFT 工程路径。
真实多轮轨迹已可记录，但工具策略 SFT、成对 GRPO、独立 final、论文实验尚未完成。

## 目录

`src/mirrorframe`：数据、标注、语义、工具、Agent、模型、训练与评估。
`configs`：冻结前的实验设置；`tests`：关键正确性测试。
`artifacts`：可复查运行产物；`docs`：研究与执行文档。
`data/final_private`：未来独立 final 保留目录，不包含现有数据的重命名副本。


## 当前试点：自动预标注后逐张审核

用户已选择机器辅助、单人逐张审核路线。审核入口为 `artifacts/annotation_assisted_v1/index.html`，本机访问 http://127.0.0.1:8765/artifacts/annotation_assisted_v1/index.html。输入自己的审核编号并载入，核对预填框/关节/侧别，可拖动修改；勾选已核对后确认下一张，结束时导出备份。原盲标页和浏览器记录保留。

审核结果不是独立双人人工证据，机器来源与人工改动可追溯。将导出文件放入 `data/annotations/assisted_pilot_v1/submissions/` 后运行：

```bash
.venv/bin/python -m mirrorframe.assisted review \
  --packet data/annotations/assisted_pilot_v1/review_packet.jsonl \
  --submission data/annotations/assisted_pilot_v1/submissions/reviewer.jsonl \
  --out artifacts/annotation_assisted_v1/review_report_v1.json
.venv/bin/python -m mirrorframe.assisted export-pairs \
  --packet data/annotations/assisted_pilot_v1/review_packet.jsonl \
  --submission data/annotations/assisted_pilot_v1/submissions/reviewer.jsonl \
  --out data/annotations/assisted_pilot_v1/pairs_reviewed_v1.jsonl
```

工具复现命令与版本见该轮进度台账；未人工确认的记录不能导出有效配对，正式状态训练仍拒绝此单人来源。

## 已接收的试点审核（2026-10-03）

审核编号001的120条记录全部通过来源、确认快照与坐标校验。派生数据在 `data/annotations/assisted_reviewed_v1/`：`manifest.json` 记录来源SHA256和统计，`review_report.json` 为逐条校验，`pairs.jsonl` 为92对/184题，`pairs.jsonl.report.json` 记录28条未导出的原因。原始备份和提交归档仅保存在本机（Git忽略），新机器若需重跑完整审核，请从备份恢复manifest指定的submission文件并核对SHA256；已导出问题对带机器/人工来源。

后续开发默认沿用本地自动预标注→助手监督→用户最终审核。下一会话先阅读执行台账和协议，在现有32对dev上建立单题/配对基线及无侧别框点诊断；训练集为60对。所有模型输入须排除派生文件中的答案、身份标签、人工记录及机器来源信息。辅助标签不等同于独立证据，当前正式状态训练门槛仍未满足。

跨服务器工作规则见根目录 `AGENTS.md`。就绪检查现在默认只读：

```bash
.venv/bin/python scripts/check_readiness.py --model /actual/path/to/Qwen3.5-4B
```

使用 `--out <新文件路径>` 才保存本机报告；Git中的旧 `artifacts/readiness.json` 保留为历史快照。缺少本机原始审核提交或旧实验目录不会撤销项目已完成状态；正式推理仍需模型、空闲GPU及诊断入口smoke通过。
