# SpatialFrame v4 · 只通过 GitHub 接手

用途与读法。供没有原 NAS 挂载的新服务器使用。先做只读核验，再选用本节的几何回放。无需单独的下载包、旧会话、91 登录凭据或原始图像。只在已授权的机器上使用仓库和计算资源。

**现行交接。** 2026-12-24 起仅使用接管机。当前分支与已恢复的本机输入见[恢复报告](../v4_local_restore/README.md)。以下原始分支与示例用于追溯首次接管，已有工作树直接从[最新进度](../../docs/progress.md)进入。

## 新服务器初次打开

仓库为 stargazer-zeno/spatialframe，分支为 research/spatialframe-v4-20261221。以下命令用于新目录。已有仓库时按[跨服务器指南](../../docs/next_stage_server_guide.md)核对实际路径、远端、分支及未提交改动。不要覆盖已有目录。建议从当前任务分支另开工作分支，避免两台机器更新同一分支。需要登录时使用目标服务器获准使用的 GitHub 身份。

```bash
git clone --branch research/spatialframe-v4-20261221 --single-branch https://github.com/stargazer-zeno/spatialframe.git spatialframe-v4
cd spatialframe-v4
git status --short --branch
git rev-parse HEAD
git log -1 --oneline
head -n 32 docs/progress.md
python3 -B -I scripts/v4_github_check.py
```

最后一条命令仅需 Python 3.10+ 标准库，无网络请求、无 GPU 操作。它检查 25 个文件的清单、轮换覆盖、多图顺序、来源分组、已提交的 S3g 数量及 S3h 对照范围。它引用原报告的正确数，不在新机器上读取金标重新计分。成功时有一行 Git-only checks passed。若失败，记录当前提交、错误、对应文件摘要和环境，优先解决取错分支或不完整克隆问题。

## 在 CPU 上重算 915 题的决策

下列命令在仓库根执行。若已有 Python 3.10 和 NumPy，直接执行最后一行即可。若需新建环境，下列命令仅安装计算依赖，不安装模型或其他项目组件。

```bash
conda create -n spatialframe-replay python=3.10 pip -y
conda activate spatialframe-replay
python -m pip install numpy==2.2.6
python -B -I scripts/v4_github_check.py --replay
```

期望输出 S2 replay MATCH 和 3,660 个决策。逐题比较四种已记录动作下的答案以及后验概率，概率绝对差须小于 1e-10。原始感知、动作调度和数据筛选并未重新执行。这里没有独立金标、没有重新训练，也不重跑模型。完整的模型和测试环境仍见[迁移指南](../../docs/next_stage_server_guide.md)第 2 节。

## 建议先做的研究

[导师汇报](../../docs/research_update_20261224.md)区分了 [SymGuard v3 论文](../../paper/acl_symguard_v3/main.pdf)与 v4 开发实验。先读 [S3h 比较设计](../v4_s3h_spatial/protocol.md)、[结果](../v4_s3h_spatial/README.md)和[角色替换实验](../v4_s3i_spatial/README.md)。排重后 687 道真实图题中，S2 无额外验证相对本地 SymPL 在 347 道左右题多对 17 道，在 340 道前后题少对 13 道。优先调查后者。可把候选框冲突、参考对象朝向分布和前后距离接近边界作为待查线索。两种方法的题干措辞和感知来源不同，不能把每次分歧都归因于某一组件。

以下例子仅用标准库交叉核对每道前后题的预测。-1 是未答。可先报告覆盖与分歧，再结合几何记录分层。不根据历史分数猜单题金标。

```bash
python3 - <<'PY'
from collections import Counter
import gzip, json
from pathlib import Path
def read(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)
base = Path('reports/v4_github/data')
groups = read(base/'groups.json.gz')
geo = {r['id']: r for r in read(base/'s2_geometry.json.gz')}
pred = read('reports/v4_s3h_spatial/matched/predictions.json.gz')
def classify(row):
    a, b = row['answers']['none'], row['answers']['sympl']
    if min(a, b) < 0:
        return 'missing'
    return 'same' if a == b else 'different'
front = [i for i in pred if groups[i][:2] == ['3DSRBench','orientation_in_front_of']]
assert len(front) == 340 and all(geo[i]['relation'] == 'REL_VIS' for i in front)
print(Counter(classify(pred[i]) for i in front))
PY
```

## 数据边界

| 仓库内路径 | 内容及用法 |
|---|---|
| data/manifest.json | 记录生产基线与各文件解压后的 SHA-256。对应 91 上的只读实验封存。 |
| data/groups.json.gz | 问题哈希映射至集合、子类、来源组和已知训练重叠标记。仅用于离线统计。 |
| data/plan.json、orders_*.json.gz | 6 个集合的 19,540 题，含原序共 41,208 个计划条目，引用 11,947 张图片的摘要。计划条数不代表已完成推理数。 |
| data/s2_*.gz | 去文本的候选框与三维观测、朝向分布、验证观测、调度、预测和 AV2 开发记录。几何行、验证行与预测行按 id 对齐。 |
| data/s3c_*.gz、s3d_*.gz | COMFORT、CV-Bench、BLINK、3DSRBench、HSSD 和 MirrorQA 的紧凑预测及部分几何观测。MirrorQA 只保留两视图的语义读出。 |
| data/s3e_*.gz、[离线可视化](../v4_s3e_readout/readout.html) | 像素分区和 CLIP 测量。HTML 从本地浏览器打开，内含抽象画布。 |
| data/receipts.json | 2026-12-24 的四份作业提交回执。它们不能证明推理结束。 |
| [S3g](../v4_s3g_specialist/README.md) | HSSD、BLINK 已完成的两种解析口径、逐题语义索引、上限和统计图。 |
| [S3f](../v4_s3f_sympl/README.md)、[S3h](../v4_s3h_spatial/README.md) | 完整控制器和固定感知对照、成对分析及紧凑预测。 |

出于数据许可、研究隔离和存储考虑，新增文件不包含原始评测图、完整题干和金标、原始生成文本、人工私有材料、模型权重、环境归档、完整运行目录或调度器数据库。以 Git 为唯一同步通道时，这些内容不会随克隆到达。已有公开模型可以按[固定清单](../v4_s3d_fullscope/specialist_files.json)和[下载说明](../v4_s3d_fullscope/README.md)恢复。模型下载不能恢复旧作业的回答。完整复算标签或新增 GPU 运行需要相应的获准输入和版本化路径适配，不能把仓库中的摘要冒充原文件。

## 分工和后续同步

此前的双机分工已结束。原队列的四份回执仅保留为历史记录，终态未知。本机后续实验须独立记录输入、运行标识、输出与成本。不得从回执补写成绩或将旧结果与新运行拼接。

以下是历史导出方法，依赖当时完整封存，本机不执行。原命令为 `python scripts/v4_github_export.py 新目录`，输出目录须事先不存在。核对解压后的摘要后再决定是否发布。另附的 readout.html 由 scripts/v4_s3e_browser.py 生成，SHA-256 为 82907bf6e00cc238913f8890b694344012d751a4302dffd99e948df7d8416063。历史进度保存在 [docs/progress.md](../../docs/progress.md)。
