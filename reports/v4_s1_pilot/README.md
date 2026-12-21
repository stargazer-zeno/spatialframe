# SpatialFrame v4 · S1 受控语言试验

2026-12-21 UTC。用于决定独立评测的来源、题型与规模。复现入口见下文。仅以开发集自动预标作诊断，实际人工检查 0 题，保留集未做预测或打分。所有产物均保留 `evidence_verified=false`。

## 对论文的决定

**把这批题留作基础能力检查。** 一个整图姿态估计器加显式规则已在开发集上答对 234/240。每张图上的基础题和参考系替换题都答对的有 56/60，准确率的提升空间仅余 4 组。参考系由英文题干明确给出，身体部位只有四类，全部要求双侧标注可见，既不需要消解多人指代，也不需要估计物体朝向。单凭这批题无法证明新方法优于 SymPL，无法证明需要多步验证。

下一轮应以有多个候选实体、视点可区分且存在自然遮挡的真实场景为主，使用能追溯采集者和事件的另一来源。先在独立开发部分对齐 SymPL、未置零几何边际、仅他者视角解锁与同预算重定位。以实体是否找对和换参考系后两题是否全对作分层诊断，重新估计功效。凡改变解析、裁剪、标记或渲染的对照都要重算受影响的视觉输入与输出。保留集不得用于挑选方法或筛难题。

## 开发集实测

| 规则 | 逐题正确 | 身体左右 | 画面左右 | 基础题和参考系题均正确 |
|---|---:|---:|---:|---:|
| 根据题干用相应参考系 | 234/240 | 115/120 | 119/120 | 56/60 |
| 始终用画面左右 | 164/240 | 45/120 | 119/120 | 19/60 |
| 始终用身体左右 | 151/240 | 115/120 | 36/120 | 16/60 |

左答案占 119/240。对每张图，用其他图片中同一题干的多数答案猜测，平票或未见过的题干猜左，答对 117/240。它只检查精确字符串捷径。姿态规则错的 6 题来自 4 张图片，腕部 4 题、膝和踝各 1 题。自动关键点本身可能有误。

| 相对基础题的变动 | 组数 | 预标答案改变 | 预测改变 | 正确判断是否变化 | 两题都对 |
|---|---:|---:|---:|---:|---:|
| 身体与画面参考系互换 | 60 | 41 | 43 | 56 | 56 |
| 较高和较低的部位互换 | 60 | 40 | 40 | 60 | 59 |
| 同义改写 | 30 | 0 | 0 | 30 | 30 |
| 增加假设光照变化的子句 | 30 | 0 | 0 | 30 | 29 |

因此，一致性可以掩盖两道题同时答错。实体替换指同一人的左右肢体，光照变化只改语言。每张图有基础题、参考系题、实体题、另一个语言对照。图像、答案及同组问题不会成组交给预测器。推理接口仅传 RGB 数组、单题文本、选项和姿态观测函数，解析器不读来源、文件名或题号。按题干定位肘、腕、膝或踝，纵坐标区分高低，横坐标与画面中线比较得到画面侧，人体姿态的左右索引给出身体侧，最后映射选项。无效或未解答计错。RTMW 使用全图 CPU 推理，无标注框，同像素复用关节点。先保存开发预测，再打开开发预标评分。这里的输入隔离只适用于新试验接口。

## 样本量

按每张独立图片上参考系两题均正确的二值事件比较两种策略。预期差值 d=0.05，双侧显著性水平 0.05，目标功效 0.80。令 q 为两方法在该事件上结果不同的比例。配对差的正态近似为

`N = ceil(((1.95996 sqrt(q) + 0.84162 sqrt(q - d²)) / d)²)`。

相对画面规则，新增成功和失败分别 40、3 组，q=43/60，估算 2,248 张。相对身体规则为 40、0 组，q=40/60，估算 2,091 张。两项控制故意忽略参考系，差异远大于计划检测的 5 个百分点，不宜据此选定正式规模。在 q 为 0.10、0.20、0.30 时，分别需 312、626、940 个独立组。300 张只是起始目标。正式比较须使用匹配竞争方法的开发分歧率、事件聚类、失效率及多重比较方案重估。不能把同图 4 题当成 4 个独立观测。

## 来源与隔离

使用 COCO Consortium 的 [2017 人体关键点标注](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm)派生题目和预标。[COCO 条款](https://raw.githubusercontent.com/cocodataset/cocodataset.github.io/master/dataset/termsofuse.htm)将标注列为 CC BY 4.0，照片由各自权利人持有。仅取档案标识为 [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) 的 license_id 4，逐图留有 Flickr 来源和原下载网址。未完成作者归属、授权存续和事件核对，外发前逐图补核。Git 不含原图和人工答卷。

- 仅一条非人群人物标注，人物框高度至少为画面 38%，双肩及左右对应部位可见。两侧高度差至少 24 像素且占图高 8%，离中线至少为宽度的 4%。符合 737 张，种子 20261221 打乱后优先 val2017，取前 520 张，全部下载及校验成功。
- 核对旧 MirrorQA、v3 公开输入和可恢复的原始 COCO 图。索引 22,498 条，含历史公开图 15,226 张。按顺序剔除旧 COCO ID 或 SHA 命中 45、批内 Flickr 编号段重合 13、历史原图或镜像 dHash 距离不超过 8 的 14、批内近似 1，余 447。编号段为 Flickr 编号整除 100000，仅作风险提示。历史未知来源、同一事件的不同机位及模型训练重叠仍未排除。
- 种子 20261222 冻结 60 张开发和 300 张候选保留。额外回查历史 2,627 个可追溯 COCO ID 对应的 Flickr 照片，未见相同编号，发现 9 张保留候选与旧图处在同一编号段。按 [隔离表](quarantine.json) 排除这 9 张，按 85 个合格候补的原顺序取前 9，另建种子 20261223 的补充批次。最终候选来自 train2017 的有 283 张，val2017 的有 17 张。与历史源数据集存在交集，模型可能见过这些照片。
- 以 `supplement/cohort/strict_ids.json` 为候选成员表，从原始和补充批次按题号取并集后只保留表内 1,200 题。不得直接对原始 300 张或两个批次全部计分。原始题序和审核包未被重写。
- 每批按冻结顺序连续每 20 题及尾组随机抽 1 题。开发 12、原保留 60、补充 2。原保留第 9 组抽到被隔离的照片，另用种子 20261224 从剩余 19 题抽 1，合计 75 次首轮检查。隔离题即使答对也不得恢复。各页面导出的 JSON 要分别保存，按清单摘要分发导入。任何错误、无效或不确定都扩审该组，关联批次有冲突则一并核对。即使全部答完也要人工解决争议，实际审核题号和通过抽检的组单列。

## 复现和交接

在项目根目录使用 spatialframe 环境。现有运行根为 `artifacts/runs/20261221T153743Z_pengxingchen-91_v4_s1`。归档、下载照片和条款留在 NAS。若需重建，使用[标注压缩包](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip)和上述条款分别保存为 annotations.zip、terms.htm。依赖只读历史目录 /root/nas/datasets/spatial_benchmarks_v3/v1，以及 /root/nas/model/rtmw_pose 的 RTMW ONNX。版本、输入和推理代码摘要见 [audit.json](audit.json)，模型摘要及开发结果见 [pilot.json](pilot.json)。下载变化或历史资产迁移需单独核对摘要。

```bash
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=/root/nas/datasets/spatialframe_v4/coco2017_v1
R="artifacts/runs/$(date -u +%Y%m%dT%H%M%SZ)_$(hostname -s)_v4_s1"
mkdir "$R"
python -B scripts/v4_s1_history.py "$R/history.json"
python -B scripts/v4_s1_sources.py "$D" "$R"
python -B scripts/v4_s1_packet.py "$R"
python -B scripts/v4_s1_dev.py "$D" "$R"
for split in dev reserved; do
  python -B scripts/v4_s1_review.py "$D" "$R" "$split" "$R/review-$split"
done
python -B scripts/v4_s1_verify.py "$D" "$R" "$R/report"
for batch in supplement redraw; do
  python -B "scripts/v4_s1_${batch}.py" "$R" "$R/report" "$R/$batch"
  python -B scripts/v4_s1_review.py "$D" "$R/$batch" reserved "$R/$batch/review-reserved"
done
python -B -m unittest discover -s tests -v
```

重建清单分别核对 [原批次](manifest.json)、[补充批次](supplement.json)、[补抽](redraw.json)。离线页面均已验证图片解码和导出。浏览器测试结果未作为审核结果导入。真实答卷到达后，以对应批次目录和新输出目录调用 `python -B scripts/v4_s1_review.py CACHE BATCH_ROOT SPLIT NEW_DEST FIRST.json [SECOND.json ...]`，按轮次传入全部答卷。导入器核对批次、抽题范围和冲突，不鉴定答卷人身份。实际审核人的身份与独立性需由项目方记录。
