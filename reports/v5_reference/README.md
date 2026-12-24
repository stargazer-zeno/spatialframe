# SpatialFrame v5 先导实验 · 把观察位置和朝向分开后，模型能重新组合吗？

用本报告判断是否扩大训练。先读[事前协议](protocol.md)，再查[分轴成绩与成对区间](pilot/README.md)、[运行配置和摘要校验值](pilot/run.json)、[替换实验](pilot/factors.json)。本次开发试点于 2026-12-24 UTC 结束。

**决定：暂停扩训。** 在 48 个合成开发场景上，互换监督四题全对 4/96，最强匹配监督 9/96。知道渲染风格的像素规则达到 94/96。两项扩大条件都未满足。1,200 个训练场景和 200 个开发场景已生成，仅取前 128 和 48 做试点。没有跑全量、LoRA、强化学习或真实集终评。

## 从 v4 到本轮问题

v4 的 [3DSRBench 对照](../v4_github/README.md)中，前后题 S2 和 SymPL 分别答对 249 和 262 道，共 340 道。左右题分别为 294 和 277 道，共 347 道。不同轴的汇总差异无法定位哪一题、哪个环节出错。此次不将合成结果用作真实错误的因果解释，也不重新计算历史准确率。[SymGuard v3 勘误](../../paper/acl_symguard_v3/ERRATA.md)单独记录论文披露问题。

可验证的问题是，**能否固定站位只换观察朝向，也能固定朝向只换站位，且仅在应当翻转时翻转答案？** 同一张图有 A、B 和目标 T。AB 表示站在 A 处，沿 B 的车头看 T，BA 反过来。AA、BB 是自身视角。前后和左右各有四个独立提示，模型每次只看一张图和当前题。每个场景在每个轴上四题全对才记 1，防止靠自身视角的高分掩盖交叉视角的失败。

[向量头](../../src/mirrorframe/reference_frame_v5.py)对每题独立估计从站位到 T 的单位方向 d 和观察单位朝向 f。在 x 向右、z 向远的坐标中，前由 d·f > 0 判定，右由 dx fz − dz fx > 0 判定。以 AB 为例，互换损失用 AA 预测的 d 与 BB 预测的 f 组合来预测 AB。它发生在训练期，推理时 AB 无法读取另三题。与在推理时调用外部几何工具验证候选答案的路线相比，待验证的增量在于对不同题内状态的可重组性施加监督。没有对照证据支持把这个设计写成已成立的独立贡献。

## 主结果

![四题全对率，按场景配对重抽样](pilot/summary.svg)

| 方法 | 四题全对 / 96 | AA 和 BB 都对 / 96 | AB 和 BA 都对 / 96 | 单题正确 / 384 |
|---|---:|---:|---:|---:|
| 冻结基座直接选词 direct | 11 | 28 | 24 | 201 |
| 直接分类 direct-mlp | 7 | 22 | 25 | 194 |
| 仅答案训练向量头 answer | 6 | 23 | 19 | 184 |
| 加几何监督 geometry | 7 | 28 | 18 | 190 |
| 几何加一致性 consistency | 9 | 27 | 23 | 193 |
| 几何加互换 interchange | 4 | 24 | 17 | 190 |
| 颜色定位加固定朝向 pixels_camera | 11 | 28 | 24 | 200 |
| 颜色定位加车灯朝向 pixels | 94 | 94 | 94 | 379 |

- 对比预设的最强匹配监督 consistency，互换多对 4 个四题单元、少对 9 个，差 **−5.21 个百分点**，按整场景配对重抽 10,000 次的 95% 区间为 [−12.50, +2.08]。扩大门槛为至少 +5 个百分点。对照由同一个开发集选出，区间固定该对照，没有校正选择效应。
- 对比共同的 geometry，互换多对 3 个单元、少对 6 个，差 −3.125 个百分点，区间 [−9.375, +3.125]。前后都为 2/48，左右从 5/48 降至 2/48。单题总数持平，交叉视角多对 3 题，自身视角少对 3 题。
- 仅限同场景内改变一个角色的题对。金标应变时，geometry 到 interchange 的双对从 11/186 升至 31/186，双错从 13/186 升至 22/186。金标应保持时，双对从 84/198 降至 66/198。同轴四题给出固定答案的单元从 75 减到 48。答案更容易变化，但变化方向和保持条件都还不可靠。题对相互重叠，独立抽样单位是 48 个场景。
- [像素规则](../../scripts/v5_pixels.py)利用固定车漆和前后灯的色域、一个近似视角及题目角色。它没有读取逐图相机、位姿、文件名线索或答案。379 题正确、4 题缺答、1 题答错，47/48 场景八题全对。强制固定朝向时只有 11/96 个四题单元全对。特权控制中，即使给出真位移和站位车自身真朝向，始终绑定自身也只有 34/96。交叉题确实要求区分角色，但简单视觉线索已足以解题。规则知道该合成域的外观，成绩不代表真实图片上的泛化。

### 先核实表示，再判断监督

冻结预测后，用 CPU 重放六组模型答案，逐项核对后替换单个预测因素。互换头在训练集本身仅为 514/1,024，位移和朝向的平均余弦为 −0.011 和 +0.044，开发集为 +0.045 和 −0.023。开发题只换入真位移答对 194/384，只换入真朝向为 202/384，两者同时换入为 384/384。最后一项仅校验符号、角色与计算公式。替换使用了特权信息，禁止计入可部署方法成绩。

两个因素都尚未表现出可靠的方向恢复能力。结果与末位特征不易读出几何、训练未充分拟合等解释都相容。单个开发种子和一种特征无法判定原因，也无法证明互换监督普遍无效。优先在训练切分上比较同预算的末位、视觉区域和角色词特征。先看能否在极小训练集拟合方向、跨角色保持同一因素，并用打乱角色对照排除固定模板。再用独立的外观与相机变化检查像素规则失效时角色组合是否仍可学。上述是后续建议，须单独冻结条件。当前开发集已有暴露，不能用作新方法的独立终评。

## 训练、资源与审核

- [生成清单](pilot/manifest.json)的种子为 20261224，共 11,200 题。训练三色集合含绿，开发为红蓝黄，留出的是颜色组合。训练与开发的图像摘要及场景 ID 无交集。开发标签保留在评分端，传给计算端的包只含图像、公开清单、训练标签及摘要。评分将缺答计错，包含常数及两个特权对照的 12 行完整结果见[机器可读表](pilot/results.json)。
- AI 按两份试点清单各自每连续 20 题抽 1 题，尾组也抽。初检 72 题，9 题目测投影存疑，扩查整组后覆盖 227 题、84 张图。未观察到明显截断或身份混淆，存疑题全部保留。人工核验 0。程序检查与 AI 目测不能确认人类可答性。
- Qwen3.5-4B 冻结，BF16、eager、关闭思考，每题取末位 2,560 维表示，直答从单词首词元二选一。五个头共享缓存，隐藏层 256，直接分类 660,993 参数，向量头各 661,764 参数。AdamW 学习率 0.001、权重衰减 0.01、每批 32 场景、20 轮末轮计分，损失等权。训练期不挑开发最佳轮。
- 单卡检查后，四个进程各用一张 PPU 独立提取不同场景的特征，每个进程处理 256 道训练题和 96 道开发题。每卡提取阶段记录的训练用时 11.55–13.21 秒，开发用时 3.57–4.03 秒，最大已分配显存约 9.42 GiB。轻量头在一张卡顺序训练。试点从启动至输出预测约 107 秒，含加载、检查和保存，不含数据生成、离线评分与环境复制。缓存上的分类速度不能当成端到端推理速度。
- 协议摘要见 [run.json](pilot/run.json)。试点使用原有兼容环境，另在离线克隆的独立环境用 4 个训练和 4 个开发场景验证分离启动及权重回读。后者仅验证工程路径。交付脚本新增分离检查模式并调整默认路径，试点模型代码、数据和训练参数未改。

## 在仓库根目录用 CPU 复算

使用 Bash、Python 3.10.22、NumPy 2.2.6、Pillow 12.2.0。下面重新生成数据、核对两组像素预测，再用保存的[逐场景预测](pilot/pred/)生成相同的表、JSON 及 SVG。无需模型或原运行目录。

```bash
set -euo pipefail
tmp=$(mktemp -d)
d=reports/v5_reference/pilot
python -B -I scripts/v5_generate.py --out "$tmp/cars" --train 1200 --dev 200 --seed 20261224
cmp "$tmp/cars/manifest.json" "$d/manifest.json"
head -n 48 "$tmp/cars/dev.jsonl" > "$tmp/dev48.jsonl"
python -B -I scripts/v5_pixels.py --data "$tmp/cars" --split dev --limit 48 --out "$tmp/rules/pixels.jsonl"
for m in pixels pixels_camera; do cmp "$tmp/rules/$m.jsonl" "$d/pred/$m.jsonl"; done
args=()
for m in geometry interchange consistency answer direct-mlp direct pixels pixels_camera; do
  args+=(--pred "$m=$d/pred/$m.jsonl")
done
python -B -I scripts/v5_score.py --gold "$tmp/dev48.jsonl" "${args[@]}" --seed 20261224 --bootstrap 10000 --out "$tmp/score"
for f in results.json README.md summary.svg; do cmp "$tmp/score/$f" "$d/$f"; done
```

将方法顺序改为 `consistency interchange geometry answer direct-mlp direct pixels pixels_camera`，改用新输出目录，可复核相对一致性监督的配对区间。保留原始报告不覆盖。

### 重建计算端输入包

在上面的同一 Bash 会话执行。使用 GNU coreutils，传输前核对输入文件校验值。压缩包外层时间戳和属主可能变化，须为实际包生成摘要。

```bash
base="$tmp/ppu"
code="$base/code"
mkdir -p "$code"
files=(scripts/v5_features.py scripts/v5_probe.py src/mirrorframe/__init__.py
       src/mirrorframe/reference_frame_v5.py scripts/v5_job.sh reports/v5_reference/protocol.md)
cp --parents "${files[@]}" "$code/"
sha256sum "${files[@]}" > "$code/sources.sha256"
(
  cd "$tmp/cars"
  sha256sum public/train.jsonl public/dev.jsonl train.jsonl manifest.json > bundle.sha256
  tar -cf "$base/inputs.tar" bundle.sha256 public images train.jsonl manifest.json
)
sha256sum "$base/inputs.tar" | cut -d ' ' -f1 > "$code/inputs.sha256"
```

保留 `ppu/code` 与同级 `inputs.tar` 的布局。计算端以 `SF_V5_ENV` 指定可运行的 PyTorch 2.7.0、Transformers 5.17.0 环境，`SPATIALFRAME_MODEL_DIR` 指向 [run.json](pilot/run.json) 所列修订的本地模型目录，`CUDA_VISIBLE_DEVICES` 只列已分配且可用的卡。在该目录执行 `bash code/scripts/v5_job.sh pilot` 可重跑短试点，输出落在新的 `runs/` 子目录。脚本会检查清单、完整分片和预测绑定。复算替换诊断需原始特征和末轮权重，使用 `python -B scripts/v5_diagnose.py --run "$run" --data "$tmp/cars" --out "$tmp/factors.json"`，其中 `run` 为回收的试点目录。模型、图像、权重、特征和完整日志留在私有存储。

**换机时的模型校验。** 冻结的抽取脚本还读取 `resource_verification_TASK001_a2.json` 作为绑定摘要的一部分。本机使用已核验的私有回执。新下载的原版模型没有此文件。以下可选命令在输入首次使用时按[固定清单](../../artifacts/paired_diagnostic_v2/model_manifest.json)校验所有运行文件，在新目录写入本次校验的回执并链接只读源文件。先将 `fresh` 和 `model_view` 分别设为新下载模型和待创建目录的绝对路径，确保两者在计算端均可读。此后将 `SPATIALFRAME_MODEL_DIR` 指向 `model_view`。新回执有独立摘要，须整轮使用同一模型目录，不能与旧特征、权重混用。原始评分重放不依赖这些文件。

```bash
python -B -I - "$fresh" "$model_view" <<'PY'
from pathlib import Path
import hashlib, json, sys
src, dst = map(lambda p: Path(p).resolve(), sys.argv[1:])
manifest = json.loads(Path("artifacts/paired_diagnostic_v2/model_manifest.json").read_bytes())
files = [item for item in manifest["files"] if item["name"] not in {".gitattributes", "LICENSE", "README.md"}]
for item in files:
    path = src / item["name"]
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    if path.stat().st_size != item["bytes"] or h.hexdigest() != item["sha256"]:
        raise ValueError(path)
dst.mkdir(mode=0o700)
for item in files:
    (dst / item["name"]).symlink_to(src / item["name"])
receipt = dict(source=manifest["repo_id"], revision=manifest["resolved_revision"],
               method="local SHA256 of model runtime files", files=files)
(dst / "resource_verification_TASK001_a2.json").write_text(json.dumps(receipt, sort_keys=True))
PY
```

## 本轮交接和文件索引

2026-12-24 UTC，试点批次 `20261224T154546Z_pilot_7600`。P0 的 v3 勘误和 P1 的受控开发试点已交付。按[冻结判据](protocol.md)暂停扩大训练。下一项候选限于训练集的方向拟合与表征可读性诊断。若要改变输入或学习方案，另行登记对照、预算和独立验证。不要沿用本文的开发成绩作为终评。

新增测试 33 项通过。v4 S2 离线回放匹配 915 题、4 种策略、3,660 个决策。全库执行 871 项，5 个历史测试方法合计 9 条错误，与接管时相同，依赖未随 Git 提供的 v2 和 v3 原始实验资产。独立进程的训练和盲评均通过小样本检查，未提交长时作业。模型权重、图片、训练检查点、完整日志和本地交接信息不随本次公开版本发布。

| 路径 | 用途、调用方式与输入输出 |
|---|---|
| [论文说明](../../paper/acl_symguard_v3/README.md) | v3 历史构建入口，先读勘误再核对稿件和冻结审计。 |
| [ERRATA.md](../../paper/acl_symguard_v3/ERRATA.md) | 现行中英勘误，从解析器和 S4 分组逻辑订正输入披露、表 2 行名，保留 PDF。 |
| [protocol.md](protocol.md) | v5 事前冻结的假设、试点前缀、预算、匹配对照与停止条件。 |
| [报告和命令](README.md) | 从先导预测、诊断与开销判断是否扩大，含离线重放、模型校验与计算端打包示例。 |
| [pilot/](pilot/) | 生成并封存。manifest.json 来自 v5_generate，run.json 索引执行参数、成本和摘要。pred/ 含 v5_probe 和 v5_pixels 的八份精简预测。v5_score 生成 README、results.json、summary.svg，v5_diagnose 生成 factors.json。 |
| [v5_generate.py](../../scripts/v5_generate.py) | 用 --out 和种子生成图像、公开题面、独立监督、封存场景和清单。 |
| [v5_pixels.py](../../scripts/v5_pixels.py) | --data、--split 读取 RGB 和角色，--out 写车灯规则及固定朝向两份 JSONL。 |
| [v5_features.py](../../scripts/v5_features.py) | 由启动脚本分卡读取本地模型及公开图文，缓存单题特征、受限词分数与校验清单。 |
| [reference_frame_v5.py](../../src/mirrorframe/reference_frame_v5.py) | v5_probe 调用，将末位特征变成位移方向、朝向、答案分数和分项损失。 |
| [v5_probe.py](../../scripts/v5_probe.py) | train 读取训练缓存和训练标签，保存五个头与优化器。eval 读取缓存和权重写六份盲预测。 |
| [v5_job.sh](../../scripts/v5_job.sh) | 在已部署的计算端验证代码和输入包，按参数启动短试点或分离训练、推理，生成独立运行目录。 |
| [v5_score.py](../../scripts/v5_score.py) | --gold 和重复 --pred 离线配对评分，--out 输出 JSON、表和图。 |
| [v5_diagnose.py](../../scripts/v5_diagnose.py) | --run、--data 核对末轮预测后逐因素替换，--out 输出训练与开发诊断。 |
| [test_v5_generate.py](../../tests/test_v5_generate.py) | 生成小样本，核对切分、投影、标签与再现。 |
| [test_v5_pixels.py](../../tests/test_v5_pixels.py) | 从可控画面检验像素规则、缺答与输入边界。 |
| [test_v5_features.py](../../tests/test_v5_features.py) | 检查题面、公开字段、切分覆盖及自身与交叉统计。 |
| [test_v5_reference_frame.py](../../tests/test_v5_reference_frame.py) | 检验几何符号、可重组性与训练损失。 |
| [test_v5_probe.py](../../tests/test_v5_probe.py) | CPU 小缓存检查训练、预测、恢复与不匹配拒绝。 |
| [test_v5_score.py](../../tests/test_v5_score.py) | 对已知答案检查配对计分、缺答、重抽样和报告。 |
| [test_v5_diagnose.py](../../tests/test_v5_diagnose.py) | 检查因素替换及冻结预测一致性。 |
