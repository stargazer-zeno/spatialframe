# 跨服务器持续推进与下一阶段执行指南

本指南与根目录 `AGENTS.md` 一起作为每次 Codex 会话的续接入口。当前已接收120条人工审核，92对有效问题：60对train、32对dev。下一阶段为**配对基线与感知瓶颈诊断**。本次迁移不启动训练，不重做已完成标注。

## 1. 资源与同步边界

| 资源 | 下一阶段用途与要求 | 同步方式 |
|---|---|---|
| 项目代码、原图、审核派生数据 | 数据校验、诊断实现与评分 | GitHub，保留目录结构 |
| CPU、内存、磁盘 | CPU校验、报告；建议32GB内存、40GB可用磁盘，属规划预算而非最低实测要求 | 新服务器准备 |
| 单张GPU | 本地Qwen3.5-4B推理；参考已验证A100 40GB，其他型号须先做兼容性和显存smoke | 查询本机空闲资源 |
| 模型完整目录 | 旧路径 `/home/ALLYOUNEED/Qwen3.5-4B`，实测约8.8GB；含权重、配置、tokenizer和processor文件 | 单独复制并校验，不随Git迁移 |
| 原始审核JSONL | 可选：重跑完整120条审核校验时需要；使用已接收92对数据不依赖它 | 单独复制，核对manifest中的SHA256 |
| 旧实验运行目录 | 可选：复查历史实验所需，缺失不抹除历史完成状态 | 单独归档/复制并核对校验清单 |
| 自动标注工具环境与权重 | 本阶段不重跑标注，无需先装；后续新增标注才需要 | 按工具脚本和依赖快照重建 |

`.venv`、`artifacts/runs/`、`artifacts/tool_views/`、原始提交目录、`temp/`及私有final不随Git迁移。不要复制旧虚拟环境作为新机运行环境。Git中的 `artifacts/readiness.json` 是旧机历史快照，不能用来判断新机GPU/模型就绪。

## 2. 同步与环境安装（现有可执行步骤）

新目录：

```bash
git clone https://github.com/stargazer-zeno/spatialframe.git
cd spatialframe
git status --short --branch
git log -1 --oneline
```

已有目录先检查工作区并保存本地工作，再执行 `git fetch origin` 和 `git pull --ff-only`。若分叉，先检查双方提交并保留工作，禁止强推或reset清理。默认同一任务只在一台服务器运行；交接后旧机不继续推进同一任务。

下面命令从项目根目录执行。先确认Python 3.10可用，再创建独立环境：

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
nvidia-smi
```

先安装与目标驱动兼容的PyTorch。旧机实测为 `torch==2.5.1+cu121`；若新机支持同一CUDA wheel，可执行：

```bash
.venv/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/python -m pip install -r configs/environment-tested.txt
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v
```

依赖快照不是跨CUDA平台锁文件。需要更换PyTorch时记录原因与完整环境，不静默升级模型栈；Transformers沿用快照中固定commit。若安装失败，保存报错并解决环境兼容性，不把测试替换为模拟推理。

检查本机CUDA：

```bash
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

### 单独转移模型和可选原始提交

在旧机生成模型校验清单（这不是模型下载）：

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from mirrorframe.io import sha256, write_json
root = Path('/home/ALLYOUNEED/Qwen3.5-4B')
write_json('/tmp/spatialframe-model-sha256.json', {
    str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*')) if p.is_file()
})
PY
```

以下是**需要替换主机和目录的传输模板**，可在新机执行：

```bash
rsync -aL --partial OLD_USER@OLD_HOST:/home/ALLYOUNEED/Qwen3.5-4B/ /NEW_MODEL_DIR/
rsync -a OLD_USER@OLD_HOST:/tmp/spatialframe-model-sha256.json /NEW_MANIFEST_PATH.json
mkdir -p data/annotations/assisted_pilot_v1/submissions
rsync -a OLD_USER@OLD_HOST:/home/pengxingchen/spatialframe/data/annotations/assisted_pilot_v1/submissions/001_assisted_v1_a0b4a3a9dc79971e.jsonl data/annotations/assisted_pilot_v1/submissions/
```

模型目录复制时使用 `-L` 展开可能存在的缓存符号链接。没有旧机SSH通道时使用等效文件传输方式，保持完整文件并用同一清单校验。不要把SSH凭据写进仓库。

在新机设置实际路径并验证所有模型文件：

```bash
export SPATIALFRAME_MODEL_DIR=/actual/path/to/Qwen3.5-4B
export SPATIALFRAME_MODEL_MANIFEST=/actual/path/to/spatialframe-model-sha256.json
.venv/bin/python - <<'PY'
import json, os
from pathlib import Path
from mirrorframe.io import sha256
root = Path(os.environ['SPATIALFRAME_MODEL_DIR'])
manifest = json.loads(Path(os.environ['SPATIALFRAME_MODEL_MANIFEST']).read_text())
assert manifest, 'empty model manifest'
for name, digest in manifest.items():
    assert sha256(root / name) == digest, name
print('Model transfer checksums verified:', len(manifest))
PY
.venv/bin/python scripts/check_readiness.py --model "$SPATIALFRAME_MODEL_DIR"
```

就绪检查默认只输出，不写仓库。可用 `--out /tmp/readiness-new-host-001.json` 保存新报告；已有输出不会覆盖。`cpu_diagnostic_preparation_ready` 代表已接收数据可用于CPU工作；`inference_resource_candidate_ready` 仅表示本地存在模型配置/权重和保守筛选出的GPU候选，仍需真实加载、tokenizer/processor、CUDA及模型smoke。筛选阈值为空闲显存至少24000MiB且利用率不超过5%，不是最低显存承诺或GPU预约；启动前再检查进程与占用，仅用一张空闲卡。

原始审核文件期望SHA256：`112c20760b4874f07826f31a3bf35e5c6b5e24bff17e744208e252c9fca50675`。恢复后就绪检查会重验其哈希及120条确认快照；未恢复时显示原始提交复验不可用，不要求用户重新标注。

## 3. 下一阶段实施任务（尚未实现，不要直接启动旧infer）

现有 `mirrorframe.cli infer` 依赖 `options`，当前审核派对数据不含该字段；不能将它直接用于本轮诊断，也不能为适配旧接口加入历史答案。下一位Codex需要实现独立诊断入口，再记录真实可执行命令。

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

> 阅读AGENTS.md、迁移指南和最新进度，检查Git状态及本机资源，继续完成“32对开发集配对基线与感知瓶颈诊断”。按指南实现缺失入口，自动完成可执行工作、测试、报告和核验页，阶段完成后同步GitHub。我只做最终结果核验。缺少GPU时先完成CPU侧工作并记录依赖；不要重做已接收标注，不要扩大到训练或独立final。

这段消息用于启动当前会话；规则和交接文档负责保存上下文，不会自动在无人启动的服务器上创建常驻任务。跨会话继续时仍先检查最新进度，避免重复实验。
