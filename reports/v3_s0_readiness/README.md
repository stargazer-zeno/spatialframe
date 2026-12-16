# SymGuard S0 资产与核验

用途与调用方式见下列命令。版本目录为 `/root/nas/datasets/spatial_benchmarks_v3/v1`，模型根为 `/root/nas/model`。修订与单位见 [protocol.json](protocol.json)。

```sh
export TMPDIR=/tmp PYTHONPATH=src:scripts
conda run -n spatialframe python scripts/v3_s0_fetch.py
for name in legacy BLINK CV-Bench 3DSRBench COMFORT
do
  conda run -n spatialframe python scripts/v3_s0_setup.py "$name" || break
done
conda run -n spatialframe python scripts/v3_s0_smoke.py reports/v3_s0_readiness/tool_3d_smoke.json
conda run -n spatialframe python -m unittest discover -s tests -v > reports/v3_s0_readiness/unittest.log 2>&1
conda run -n spatialframe python scripts/v3_s0_recount.py
```

模型只接收公开题干、选项和按清单顺序读取的图像。公开文件中图像名使用文件内容摘要。原始发布文件、来源标识、配对关系、角度及标签保存在独立目录。P5 两个标签协议保留机器来源，数据复算不增加人工证据。

SymPL 第 4.1.2 节将 3DSRBench 的物体参照左右、前后和面对映射为 left/right、visibility 和 facing。公开实现未附逐题 ID；此处的标记表示官方类别成员。3DSRBench 的 HSSD 部分由作者另行发布。COMFORT 采用官方英语实验模板与评测代码；不将原版数据计为 COMFORT#、VI 或 Multi。[SymPL](https://github.com/AIRLABkhu/SymPL) · [3DSRBench 发布者说明](https://huggingface.co/datasets/ccvl/3DSRBench/discussions/2) · [COMFORT](https://github.com/sled-group/COMFORT)

CV-Bench 使用完整 Parquet 作为来源，保留 COCO 与 ADE20K 空间题以及 3D 深度和距离题。实际评测像素包含有些任务所绘的标记。像素查重比较解码后的 RGB 尺寸和内容，不能证明经过裁剪、缩放、加框或有损重编码的源照片相互独立。

CV-Bench 实有空间关系 650 题（COCO 359、ADE20K 291），深度与距离各 600 题。COCO 空间关系题源行 1291 与 MirrorQA 训练图像像素一致。查重回执记录训练 ID、公开评测 ID、像素摘要及整组排除列表。3DSRBench 的原始照片与发布版题图均纳入训练重叠核查。
