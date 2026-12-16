# SymGuard S0 资产与核验

用途与调用方式见下列命令。版本目录为 `/root/nas/datasets/spatial_benchmarks_v3/v1`，模型根为 `/root/nas/model`。修订与单位见 [protocol.json](protocol.json)。

```sh
export TMPDIR=/tmp PYTHONPATH=src:scripts
conda run -n spatialframe python scripts/v3_s0_fetch.py
for name in legacy BLINK CV-Bench 3DSRBench COMFORT
do
  conda run -n spatialframe python scripts/v3_s0_setup.py "$name" || break
done
if [ ! -e reports/v3_s0_readiness/seal.json ]; then
  conda run -n spatialframe python scripts/v3_s0_smoke.py reports/v3_s0_readiness/tool_3d_smoke.json || exit 1
  conda run -n spatialframe python -m unittest discover -s tests -v > reports/v3_s0_readiness/unittest.log 2>&1 || exit 1
fi
conda run -n spatialframe python scripts/v3_s0_recount.py
```

模型只接收公开题干、选项和按清单顺序读取的图像。公开文件中图像名使用文件内容摘要。原始发布文件、来源标识、配对关系、角度及标签保存在独立目录。P5 两个标签协议保留机器来源，数据复算不增加人工证据。

SymPL 第 4.1.2 节将 3DSRBench 的物体参照左右、前后和面对映射为 left/right、visibility 和 facing。公开实现未附逐题 ID；此处的标记表示官方类别成员。3DSRBench 的 HSSD 部分由作者另行发布。COMFORT 采用官方英语实验模板与评测代码；不将原版数据计为 COMFORT#、VI 或 Multi。[SymPL](https://github.com/AIRLABkhu/SymPL) · [3DSRBench 发布者说明](https://huggingface.co/datasets/ccvl/3DSRBench/discussions/2) · [COMFORT](https://github.com/sled-group/COMFORT)

CV-Bench 使用完整 Parquet 作为来源，保留 COCO 与 ADE20K 空间题以及 3D 深度和距离题。实际评测像素包含有些任务所绘的标记。像素查重比较解码后的 RGB 尺寸和内容，不能证明经过裁剪、缩放、加框或有损重编码的源照片相互独立。

CV-Bench 实有空间关系 650 题（COCO 359、ADE20K 291），深度与距离各 600 题。COCO 空间关系题源行 1291 与 MirrorQA 训练图像像素一致。查重回执记录训练 ID、公开评测 ID、像素摘要及整组排除列表。3DSRBench 的原始照片与发布版题图均纳入训练重叠核查。

## 发布分母与评测口径

| 基准 | 公开条数 | 划分及计分说明 |
|---|---:|---|
| MirrorQA | 3,910 | train 2,247、dev 556、test 1,107；R0 训练五折为 450、450、449、449、449。 |
| P5-CrossConsensus | 457 | Body 174、Screen 283，共有 121 个 Body/Screen 对。 |
| P5-312 | 624 | 同图 Body 与 Screen 各 312 题，配成 312 对。 |
| 3DSRBench | 6,823 | COCO 5,157、HSSD 1,666；3,364 个完整 FlipEval 对和 95 个单行组。循环换序另存两个官方 TSV，分别为 11,686 与 3,532 行。 |
| COMFORT | 12,580 | Camera 3,700，Addressee、Intrinsic、未指明各 2,960。每条轨迹 37 帧、36 个独立角度，去掉重复端点和未指明参考系后可计分 9,360 题。 |
| CV-Bench | 1,850 | Relation 650、Depth 600、Distance 600。 |
| BLINK val | 400 | Multi-view_Reasoning 133、Spatial_Relation 143、Relative_Depth 124；双图按发布顺序提供。 |

COCO 的 SymPL 三个类别共 1,039 题，左右 349、前后 344、相向 346。源图审计发现 9 张 COCO 原图与 MirrorQA train 像素相同，影响 20 题。评测需要按照 [readiness.json](readiness.json) 的 `exclude_ids` 整组排除；保留的官方总分母可用于复现发布规模。排除后 3DSRBench 可用 6,803 条，CV-Bench 可用 1,849 条。原始归档索引覆盖 3,155 张图像，其中 3,153 张被题目直接引用，另两张 HSSD 图像仅存在于原始发布包。完整跨集矩阵、公开与金标清单摘要、原始归档索引位置及各分母见[独立复算](independent_recount.json)。

## 单图冒烟

冻结图像 `1d74e5de5ac5bb042e9e` 的尺寸为 640 × 428。单卡任务 `20261216T041852Z-91-5b06c5ad` 在节点 93 完成，推理工作树源提交为 `6eedae52160aa42de6c9a15716dfa7959a0df8be`。复用了 R0 检测框及 RTMW 关键点，在原图上运行 Depth Pro，在裁剪图上运行 Orient-Anything。坐标轴为 X 向右、Y 向上、Z 远离相机。

| 量 | 实测输出 |
|---|---|
| 等效焦距与框内核内点 | 6,368 px，5,406 点 |
| 质心中位数与三轴标准差 | (−0.0827, 0.1774, 30.1406) m；(0.1171, 0.1856, 0.2548) m |
| 朝向分布 | 360 档，熵 5.1653 nats，环形均值 0.1538 rad |
| 肩、髋融合 | 均值 1.7724 rad，集中度 1.1283，角不确定性 0.9414 rad |

单图结果记录模型估计及内部散布，未经独立三维真值验证。完整概率、角度、关键点与输入摘要见[冒烟回执](tool_3d_smoke.json)。权重、图像、原始压缩包与分离清单存放在 NAS；Git 保存协议、代码、回执和报告。
